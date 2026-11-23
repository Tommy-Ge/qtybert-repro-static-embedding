"""
用 QTyBERT 把日志转成向量（复现论文第 4 节）

论文没有公开代码，这里按论文描述自己实现，细节上的取舍见各处注释。
QTyBERT = SysBE（量化过的 TinyBERT）+ CroSysEh（把 TinyBERT 向量映射到 BERT 空间的小网络）

三步：
  1. 构建 SysBE：TinyBERT 导出为 ONNX → 用目标系统 70 条无标签日志校准 → 约 20% 的线性层量化为 INT8
  2. 训练 CroSysEh：25,000 条无标签日志分别过 BERT（教师）和原始 TinyBERT（学生），
     训练 h' = h_S + B·A·h_S，让学生向量尽量接近教师向量（均方误差）
  3. 应用：目标日志 → SysBE → CroSysEh → 768 维向量

运行：
  uv run --python 3.12 --with torch --with transformers --with onnx --with onnxruntime \
      --with drain3 --with scikit-learn \
      qtybert.py --unlabeled demo_unlabeled.log --target demo_bgl.log --out demo_qtybert.npy
"""

import argparse
import os
import random
import time

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
from torch import nn
from transformers import AutoModel, AutoTokenizer

from bert2vec import embed as bert_embed
from log2vec import preprocess

TEACHER = "bert-base-uncased"  # 标准 BERT：12 层，768 维
STUDENT = "huawei-noah/TinyBERT_General_4L_312D"  # TinyBERT：4 层，312 维


def read_texts(path):
    with open(path, encoding="utf-8", errors="ignore") as f:
        parsed = [p for p in map(preprocess, f) if p]
    return [text for text, _ in parsed], [label for _, label in parsed]


# ---------- 第 1 步：SysBE ----------
class MeanPooled(nn.Module):
    """把均值池化也放进 ONNX 图里，导出后模型直接输出整条日志的向量"""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask, token_type_ids):
        hidden = self.model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids).last_hidden_state
        mask = attention_mask.unsqueeze(-1).float()
        return (hidden * mask).sum(1) / mask.sum(1)


class CalibrationReader(CalibrationDataReader):
    def __init__(self, feeds):
        self.feeds = iter(feeds)

    def get_next(self):
        return next(self.feeds, None)


def tokenize_np(tokenizer, texts, max_length):
    enc = tokenizer(texts, padding=True, truncation=True, max_length=max_length, return_tensors="np")
    return {k: enc[k].astype(np.int64) for k in ("input_ids", "attention_mask", "token_type_ids")}


def build_sysbe(student, tokenizer, calib_texts, workdir, quant_ratio, max_length):
    fp32_path = os.path.join(workdir, "tinybert_fp32.onnx")
    int8_path = os.path.join(workdir, "sysbe_int8.onnx")

    dummy = tokenizer(["kernel info generating core"], return_tensors="pt")
    torch.onnx.export(
        MeanPooled(student).eval(),
        (dummy["input_ids"], dummy["attention_mask"], dummy["token_type_ids"]),
        fp32_path,
        input_names=["input_ids", "attention_mask", "token_type_ids"],
        output_names=["embedding"],
        dynamic_axes={n: {0: "batch", 1: "seq"} for n in ("input_ids", "attention_mask", "token_type_ids")},
        opset_version=17,
        dynamo=False,
    )

    # 找出 Transformer 编码器里的线性层（Q/K/V、注意力输出、前馈层），取约 20% 量化。
    # 论文没说是哪 20%，这里选计算量最大的前馈层（intermediate / output.dense），从第 0 层往后取
    graph = onnx.load(fp32_path).graph
    linear = [n.name for n in graph.node if n.op_type == "MatMul" and any(k in n.name for k in ("query", "key", "value", "dense"))]
    ffn = [n for n in linear if "/intermediate/" in n or ("/output/dense" in n and "/attention/" not in n)]
    to_quantize = ffn[: max(1, round(len(linear) * quant_ratio))]
    print(f"  线性层共 {len(linear)} 个，量化其中 {len(to_quantize)} 个：")
    for n in to_quantize:
        print(f"    {n}")

    # 校准：让模型读一遍目标系统的少量日志，记录各层数值范围，据此确定 INT8 的缩放比例
    feeds = [tokenize_np(tokenizer, [t], max_length) for t in calib_texts]
    quantize_static(
        fp32_path,
        int8_path,
        CalibrationReader(feeds),
        quant_format=QuantFormat.QDQ,
        weight_type=QuantType.QInt8,
        activation_type=QuantType.QInt8,
        nodes_to_quantize=to_quantize,
        per_channel=True,
        calibrate_method=CalibrationMethod.MinMax,
    )
    return int8_path


# ---------- 第 2 步：CroSysEh ----------
class CroSysEh(nn.Module):
    """h' = h_S + B·A·h_S

    TinyBERT 是 312 维、BERT 是 768 维，残差项 h_S 维度对不上。论文没写怎么处理，
    这里把 h_S 补零到 768 维（不引入额外参数）。r=224 时参数量约 24 万，
    与论文报告的 968 KB 大致吻合。
    """

    def __init__(self, d_s, d_t, r):
        super().__init__()
        self.d_t = d_t
        self.A = nn.Linear(d_s, r, bias=False)
        self.B = nn.Linear(r, d_t, bias=False)

    def forward(self, h_s):
        residual = nn.functional.pad(h_s, (0, self.d_t - h_s.size(-1)))
        return residual + self.B(self.A(h_s))


def train_crosyseh(h_s, h_t, r, epochs, lr, batch_size):
    h_s, h_t = torch.from_numpy(h_s), torch.from_numpy(h_t)
    phi = CroSysEh(h_s.size(1), h_t.size(1), r)
    opt = torch.optim.Adam(phi.parameters(), lr=lr)
    for epoch in range(epochs):
        total = 0.0
        for idx in torch.randperm(len(h_s)).split(batch_size):
            loss = ((phi(h_s[idx]) - h_t[idx]) ** 2).sum(-1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        if epoch % 20 == 0 or epoch == epochs - 1:
            print(f"  第 {epoch + 1:>3} 轮  MSE = {total / len(h_s):.4f}")
    return phi.eval()


# ---------- 第 3 步：应用 ----------
def encode_with_sysbe(session, tokenizer, texts, batch_size, max_length):
    out = []
    for i in range(0, len(texts), batch_size):
        out.append(session.run(None, tokenize_np(tokenizer, texts[i : i + batch_size], max_length))[0])
    return np.concatenate(out).astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--unlabeled", required=True, help="无标签日志，用于校准 SysBE 和训练 CroSysEh（不能与测试集重叠）")
    parser.add_argument("--target", required=True, help="要转成向量的目标日志")
    parser.add_argument("--out", default="qtybert_embeddings.npy")
    parser.add_argument("--workdir", default="qtybert_model", help="存放 SysBE 和 CroSysEh 的文件夹")
    parser.add_argument("--calib-size", type=int, default=70)
    parser.add_argument("--train-size", type=int, default=25000)
    parser.add_argument("--quant-ratio", type=float, default=0.2)
    parser.add_argument("--rank", type=int, default=224)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--threads", type=int, default=8, help="应用阶段的 CPU 线程数")
    parser.add_argument("--train-device", choices=["cpu", "mps"], default="cpu", help="生成 CroSysEh 训练数据用的设备（论文用 GPU）")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.workdir, exist_ok=True)
    unlabeled, _ = read_texts(args.unlabeled)
    tokenizer = AutoTokenizer.from_pretrained(STUDENT)
    student = AutoModel.from_pretrained(STUDENT).eval()

    print("[1/3] 构建 SysBE")
    start = time.perf_counter()
    calib_texts = random.sample(unlabeled, args.calib_size)
    sysbe_path = build_sysbe(student, tokenizer, calib_texts, args.workdir, args.quant_ratio, args.max_length)
    print(f"  完成，耗时 {time.perf_counter() - start:.1f} 秒，SysBE 大小 {os.path.getsize(sysbe_path) / 1e6:.1f} MB\n")

    print("[2/3] 训练 CroSysEh")
    train_texts = random.sample(unlabeled, min(args.train_size, len(unlabeled)))
    start = time.perf_counter()
    teacher = AutoModel.from_pretrained(TEACHER).to(args.train_device).eval()
    teacher_tok = AutoTokenizer.from_pretrained(TEACHER)
    h_t = bert_embed(train_texts, teacher_tok, teacher, args.train_device, args.batch_size, args.max_length)
    h_s = bert_embed(train_texts, tokenizer, student.to(args.train_device), args.train_device, args.batch_size, args.max_length)
    print(f"  教师/学生向量生成完毕：{h_t.shape} / {h_s.shape}，耗时 {time.perf_counter() - start:.1f} 秒")
    phi = train_crosyseh(h_s, h_t, args.rank, args.epochs, args.lr, args.batch_size)
    phi_path = os.path.join(args.workdir, "crosyseh.pt")
    torch.save(phi.state_dict(), phi_path)
    print(f"  完成，总耗时 {time.perf_counter() - start:.1f} 秒，CroSysEh 大小 {os.path.getsize(phi_path) / 1e3:.0f} KB\n")

    print("[3/3] 用 QTyBERT 编码目标日志（只用 CPU）")
    texts, labels = read_texts(args.target)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = args.threads
    session = ort.InferenceSession(sysbe_path, opts, providers=["CPUExecutionProvider"])
    torch.set_num_threads(args.threads)
    start = time.perf_counter()
    h = encode_with_sysbe(session, tokenizer, texts, args.batch_size, args.max_length)
    with torch.no_grad():
        vectors = phi(torch.from_numpy(h)).numpy()
    elapsed = time.perf_counter() - start

    np.save(args.out, vectors)
    print(f"  共 {len(texts)} 条日志 → 向量矩阵 {vectors.shape}，已保存到 {args.out}")
    print(f"  生成耗时 {elapsed:.1f} 秒，平均每条 {elapsed / len(texts) * 1000:.2f} ms（{args.threads} 线程 CPU）")
    if None not in labels:
        labels_out = args.out.replace(".npy", "") + "_labels.npy"
        np.save(labels_out, np.array(labels, dtype=np.int64))
        print(f"  标签已保存到 {labels_out}")


if __name__ == "__main__":
    main()
