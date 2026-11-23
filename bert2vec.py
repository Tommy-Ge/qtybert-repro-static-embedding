"""
用 BERT 把日志转成向量（复现论文 3.1.3 节的 BERT 方法）

和 log2vec.py 的区别：
  - 不需要 Drain 解析模板，直接把预处理后的整句日志喂给 BERT
  - 用 WordPiece 把生词切成子词（如 ksoftirqd → ks ##oft ##ir ##q ##d），没有 OOV 问题
  - 取 BERT 最后一层所有子词向量的平均值（均值池化），得到 768 维向量

运行（首次会从 Hugging Face 下载 bert-base-uncased，约 440MB）：
  uv run --python 3.12 --with torch --with transformers --with drain3 --with scikit-learn \
      bert2vec.py demo_bgl.log --out demo_bert.npy
  加 --device mps 可用 Mac 的 GPU 加速；默认 cpu，与论文的纯 CPU 部署设置一致
"""

import argparse
import time

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from log2vec import preprocess  # 与静态词嵌入用完全相同的预处理，保证公平比较


@torch.no_grad()
def embed(texts, tokenizer, model, device, batch_size, max_length, pooling="mean"):
    """pooling="mean" 是论文对 BERT 的做法；"cls" 是 bge 这类句向量模型的官方用法（取 [CLS] 并做 L2 归一化）"""
    vectors = []
    for i in range(0, len(texts), batch_size):
        batch = tokenizer(
            texts[i : i + batch_size], padding=True, truncation=True, max_length=max_length, return_tensors="pt"
        ).to(device)
        hidden = model(**batch).last_hidden_state  # (批大小, 子词数, 768)
        if pooling == "cls":
            v = hidden[:, 0]
            vectors.append(torch.nn.functional.normalize(v, dim=-1).cpu().numpy())
            continue
        # 均值池化：只平均真实子词，不算补齐用的 [PAD]
        mask = batch["attention_mask"].unsqueeze(-1).float()
        vectors.append(((hidden * mask).sum(1) / mask.sum(1)).cpu().numpy())
    return np.concatenate(vectors).astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("log_file")
    parser.add_argument("--model", default="bert-base-uncased", help="论文用的是 BERT-base（12 层、768 维）")
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--threads", type=int, default=8, help="CPU 线程数（论文比较了 4 核和 8 核）")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--dedup", action="store_true", help="相同文本只算一次（类似 LAnoBERT 的日志字典），大幅提速")
    parser.add_argument("--out", default="bert_embeddings.npy")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    with open(args.log_file, encoding="utf-8", errors="ignore") as f:
        parsed = [p for p in map(preprocess, f) if p]
    texts = [text for text, _ in parsed]
    labels = [label for _, label in parsed]

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model).to(args.device).eval()

    to_embed = sorted(set(texts)) if args.dedup else texts
    start = time.perf_counter()
    vectors = embed(to_embed, tokenizer, model, args.device, args.batch_size, args.max_length)
    elapsed = time.perf_counter() - start
    if args.dedup:
        index = {t: i for i, t in enumerate(to_embed)}
        vectors = vectors[[index[t] for t in texts]]

    np.save(args.out, vectors)
    print(f"共 {len(texts)} 条日志（实际送进 BERT {len(to_embed)} 条）→ 向量矩阵 {vectors.shape}，已保存到 {args.out}")
    print(f"设备 {args.device}，生成耗时 {elapsed:.1f} 秒，平均每条 {elapsed / len(texts) * 1000:.2f} ms")
    if None not in labels:
        labels_out = args.out.replace(".npy", "") + "_labels.npy"
        np.save(labels_out, np.array(labels, dtype=np.int64))
        print(f"标签已保存到 {labels_out}（异常 {sum(labels)} 条，占 {sum(labels) / len(labels):.2%}）")

    sample = texts[0]
    print(f"\n示例：{sample}")
    print(f"WordPiece 切分：{tokenizer.tokenize(sample)}")
    print(f"向量前5维：{np.round(vectors[0][:5], 4)}")


if __name__ == "__main__":
    main()
