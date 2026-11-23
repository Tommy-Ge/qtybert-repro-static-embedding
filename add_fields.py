"""
给日志向量拼上"组件 + 级别"的独热特征，并打印两个不用向量的基线

为什么需要：
  BGL 测试集里没见过的异常几乎都来自一种全新告警（KERNREC），它和训练集里一条标为正常的消息几乎一样，
  任何文本向量都会把它判成正常。但训练集里 KERNEL 上报的 FATAL 有约 89% 是异常，
  所以没见过的文本应当回退到"哪个组件上报、什么级别"来判断。

输出：
  <out>         原向量 + 独热特征（组合种类只取训练段和验证段出现过的）
  <out>_labels  标签
  另外打印两个基线（只用训练段统计）：
    查表            每种文本取训练段的多数标签，没见过的一律判正常
    查表 + 字段回退  没见过的文本按训练段里该"组件 + 级别"的异常率判断（> 0.5 判异常）

之后用 train_detectors.py 的 --text-dims / --text-dropout / --gate-unseen 训练和测试，见 README。

运行：
  uv run --python 3.12 --with drain3 --with scikit-learn add_fields.py data/BGL/bgl_500k.log \
      --split data/BGL/bgl500k_split.npy --unseen data/BGL/bgl500k_unseen.npy \
      --embeddings data/BGL/bgl500k_student.npy --out data/BGL/bgl500k_student_fields.npy
"""

import argparse
from collections import Counter, defaultdict

import numpy as np

from log2vec import BGL_PATTERN, preprocess


def f1_score(pred, true):
    tp = (pred & true).sum()
    fp = (pred & ~true).sum()
    fn = (~pred & true).sum()
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("log_file")
    parser.add_argument("--split", required=True, help="make_split.py 生成的 *_split.npy")
    parser.add_argument("--unseen", required=True, help="make_split.py 生成的 *_unseen.npy")
    parser.add_argument("--embeddings", required=True, help="与日志一一对应的向量矩阵，例如 student.py 的输出")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    texts, labels, keys = [], [], []
    with open(args.log_file, encoding="utf-8", errors="ignore") as f:
        for line in f:
            p = preprocess(line)
            if not p:
                continue
            m = BGL_PATTERN.match(line.strip())
            assert m, "目前只支持 BGL 格式（需要组件和级别字段）"
            texts.append(p[0])
            labels.append(p[1])
            keys.append((m.group(2), m.group(3)))
    labels = np.array(labels, dtype=bool)
    splits, unseen = np.load(args.split), np.load(args.unseen)
    X = np.load(args.embeddings)
    assert len(splits) == len(texts) == len(X), "切分文件、向量和日志条数不一致"

    # ---------- 独热特征 ----------
    vocab = sorted({k for k, s in zip(keys, splits) if s in (0, 1)})
    index = {k: i for i, k in enumerate(vocab)}
    F = np.zeros((len(keys), len(vocab)), dtype=np.float32)
    for i, k in enumerate(keys):
        if k in index:  # 训练和验证段都没出现过的组合保持全零
            F[i, index[k]] = 1
    np.save(args.out, np.hstack([X, F]))
    np.save(args.out.replace(".npy", "") + "_labels.npy", labels.astype(np.int64))
    print(f"{len(vocab)} 种 (组件, 级别) 组合 → 向量 {X.shape[1]} 维 + 独热 {len(vocab)} 维，已保存到 {args.out}")
    print(f"之后训练检测器时用 --text-dims {X.shape[1]}")

    # ---------- 不用向量的两个基线 ----------
    train = splits == 0
    votes = defaultdict(Counter)
    rate = defaultdict(list)
    for t, k, y, s in zip(texts, keys, labels, splits):
        if s == 0:
            votes[t][y] += 1
            rate[k].append(y)
    prior = {k: np.mean(v) for k, v in rate.items()}
    print("\n训练段里各 (组件, 级别) 的异常率（条数 ≥ 100）：")
    for k in sorted(prior):
        if len(rate[k]) >= 100:
            print(f"  {k[0]:<10}{k[1]:<9}{len(rate[k]):>8} 条  异常率 {prior[k]:.1%}")

    test = splits == 2
    for name, backoff in [("查表", False), ("查表 + 字段回退", True)]:
        pred = np.array([votes[t].most_common(1)[0][0] if t in votes else backoff and prior.get(k, 0) > 0.5
                         for t, k in zip(texts, keys)], dtype=bool)
        print(f"{name}：测试集全部 F1 {f1_score(pred[test], labels[test]):.2%}，"
              f"未见文本 F1 {f1_score(pred[test & unseen], labels[test & unseen]):.2%}")
    print(f"（训练段共 {train.sum()} 条）")


if __name__ == "__main__":
    main()
