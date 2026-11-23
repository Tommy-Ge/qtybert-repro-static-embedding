"""
BERT + 缓存：相同的预处理后文本只过一次 BERT，之后直接查表（对比 QTyBERT 的"压缩模型"提速思路）

和 bert2vec.py --dedup 的区别：--dedup 是把整个文件去重后一次算完，相当于提前看到了未来的日志；
这里按部署时的真实顺序模拟：
  1. 离线阶段：训练集 + 验证集里出现过的文本先算好，放进缓存（算作训练成本，与 CroSysEh 训练同理）
  2. 在线阶段：测试集日志按时间顺序、每次来一块（--chunk 条），块内先查缓存，
     没命中的文本去重后送进编码器，算完放进缓存；计时包含查表和拼装
  3. 对照：从测试集随机抽 --nocache-sample 条，不用缓存逐条编码（论文的做法），估计每条耗时

缓存是无损的：同一文本得到的向量和不用缓存时相同（只有补齐长度不同带来的浮点误差），
所以检测效果与不用缓存完全一样，缓存只影响速度。这里会顺便核对一下。
run_cached 与编码器无关，student.py 也用它来测学生模型的耗时。

运行：
  uv run --python 3.12 --with torch --with transformers --with drain3 --with scikit-learn \
      bert_cache.py data/BGL/bgl_500k.log --split data/BGL/bgl500k_split.npy --out data/BGL/bgl500k_bert.npy
  换成 bge-small 句向量模型（方向一的教师）：
      ... --model BAAI/bge-small-en-v1.5 --pooling cls --out data/BGL/bgl500k_bge.npy
"""

import argparse
import random
import time

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from bert2vec import embed
from log2vec import preprocess


def read_split_texts(log_file, split_file):
    with open(log_file, encoding="utf-8", errors="ignore") as f:
        parsed = [p for p in map(preprocess, f) if p]
    texts = [text for text, _ in parsed]
    labels = np.array([label for _, label in parsed], dtype=np.int64)
    splits = np.load(split_file)
    assert len(splits) == len(texts), "切分文件和日志条数不一致，请用同一份日志生成"
    return texts, labels, splits


def run_cached(texts, labels, splits, encode, out, chunk=1000, nocache_sample=5000, seed=42):
    """encode：输入一组文本，返回 (条数, 维度) 的 float32 矩阵"""
    # ---------- 1. 离线阶段：训练集 + 验证集的文本预先放进缓存 ----------
    warm = sorted({t for t, s in zip(texts, splits) if s in (0, 1)})
    start = time.perf_counter()
    cache = dict(zip(warm, encode(warm)))
    warm_time = time.perf_counter() - start
    n_trainval = int(np.isin(splits, (0, 1)).sum())
    print(f"[离线] 训练+验证 {n_trainval} 条日志，{len(warm)} 种文本 → 预先算好放进缓存，耗时 {warm_time:.1f} 秒")

    # ---------- 2. 在线阶段：测试集按时间顺序一块一块到达 ----------
    test_idx = np.flatnonzero(splits == 2)
    test_texts = [texts[i] for i in test_idx]
    misses = 0
    start = time.perf_counter()
    test_vecs = []
    for i in range(0, len(test_texts), chunk):
        block = test_texts[i : i + chunk]
        new = sorted({t for t in block if t not in cache})
        if new:
            cache.update(zip(new, encode(new)))
            misses += len(new)
        test_vecs.append(np.stack([cache[t] for t in block]))
    online_time = time.perf_counter() - start
    test_vecs = np.concatenate(test_vecs)
    cached_ms = online_time / len(test_texts) * 1000
    print(f"[在线] 测试集 {len(test_texts)} 条日志，每块 {chunk} 条；"
          f"缓存未命中 {misses} 种文本（命中率 {1 - misses / len(test_texts):.2%}）")
    print(f"       耗时 {online_time:.1f} 秒，摊销后平均每条 {cached_ms:.4f} ms")

    # ---------- 3. 对照：不用缓存，逐条编码 ----------
    rng = random.Random(seed)
    sample = sorted(rng.sample(range(len(test_texts)), min(nocache_sample, len(test_texts))))
    start = time.perf_counter()
    plain = encode([test_texts[i] for i in sample])  # 保持时间顺序，不去重
    plain_ms = (time.perf_counter() - start) / len(sample) * 1000
    a, b = plain, test_vecs[sample]
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    print(f"[对照] 不用缓存：抽 {len(sample)} 条测试日志，平均每条 {plain_ms:.3f} ms"
          f" → 缓存提速 {plain_ms / cached_ms:.1f} 倍；估计整个测试集需 {plain_ms * len(test_texts) / 1000:.0f} 秒")
    print(f"       核对：缓存向量与逐条计算的向量，余弦相似度最小 {cos.min():.6f}，最大绝对误差 {np.abs(a - b).max():.2e}")

    # ---------- 输出与日志一一对应的向量矩阵（间隔段只是为了对齐，不计时，检测时会丢弃） ----------
    rest = sorted({texts[i] for i in np.flatnonzero(splits == -1)} - cache.keys())
    if rest:
        cache.update(zip(rest, encode(rest)))
    vectors = np.stack([cache[t] for t in texts])
    np.save(out, vectors)
    labels_out = out.replace(".npy", "") + "_labels.npy"
    np.save(labels_out, labels)
    print(f"向量矩阵 {vectors.shape} 已保存到 {out}，标签已保存到 {labels_out}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("log_file")
    parser.add_argument("--split", required=True, help="make_split.py 生成的 *_split.npy")
    parser.add_argument("--model", default="bert-base-uncased")
    parser.add_argument("--pooling", choices=["mean", "cls"], default="mean", help="BERT 用 mean（论文做法），bge 用 cls")
    parser.add_argument("--threads", type=int, default=8, help="CPU 线程数（论文比较了 4 核和 8 核）")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--chunk", type=int, default=1000, help="在线阶段每次到达多少条日志")
    parser.add_argument("--nocache-sample", type=int, default=5000, help="不用缓存的对照组抽多少条测试日志")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    texts, labels, splits = read_split_texts(args.log_file, args.split)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model).eval()

    def encode(batch_texts):
        return embed(batch_texts, tokenizer, model, "cpu", args.batch_size, args.max_length, args.pooling)

    run_cached(texts, labels, splits, encode, args.out, args.chunk, args.nocache_sample, args.seed)


if __name__ == "__main__":
    main()
