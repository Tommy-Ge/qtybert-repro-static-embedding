"""
按日期把 BGL 日志切成 训练 / 验证 / 间隔 / 测试，并标出测试集里"训练时没见过的文本"

为什么要这样做：
  预处理后 BGL 的文本高度重复（500k 条只有约 8k 种不同文本），而且同一文本的标签几乎总是一致。
  随机切分或紧挨着切分时，测试集里的文本训练时基本都见过，任何方法都能"查表"拿到满分。
  所以这里学论文：测试集在时间上晚于训练集，中间空出一段间隔；
  并单独标出测试集里的"未见文本"（预处理后的文本没在训练集和验证集里出现过），
  各种表示方法真正的差距主要体现在这部分。

输出（与 bert2vec.py 的 --out 同一前缀，方便 train_detectors.py 使用）：
  <prefix>_split.npy   每条日志属于哪一段：0=训练，1=验证，2=测试，-1=间隔（丢弃）
  <prefix>_unseen.npy  每条日志的文本是否没在训练集和验证集中出现过（只对测试集有意义）
  另外打印各段的规模、异常占比，以及"查表"基线的效果

运行：
  uv run --python 3.12 --with drain3 --with scikit-learn make_split.py data/BGL/bgl_500k.log \
      --prefix data/BGL/bgl500k --val-start 2005.09.25 --gap-start 2005.10.02 --test-start 2005.10.09
"""

import argparse
from collections import Counter, defaultdict

import numpy as np

from log2vec import preprocess

SPLIT_NAMES = {0: "训练集", 1: "验证集", -1: "间隔", 2: "测试集"}


def assign(date, val_start, gap_start, test_start):
    # BGL 的日期是 yyyy.mm.dd，按字符串比较即可得到先后顺序
    if date < val_start:
        return 0
    if date < gap_start:
        return 1
    if date < test_start:
        return -1
    return 2


def f1_score(pred, true):
    tp = (pred & true).sum()
    fp = (pred & ~true).sum()
    fn = (~pred & true).sum()
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("log_file")
    parser.add_argument("--prefix", required=True, help="输出文件前缀，例如 data/BGL/bgl500k")
    parser.add_argument("--val-start", required=True, help="验证集起始日期（含），格式 yyyy.mm.dd")
    parser.add_argument("--gap-start", required=True, help="间隔起始日期（含），这段日志丢弃不用")
    parser.add_argument("--test-start", required=True, help="测试集起始日期（含）")
    args = parser.parse_args()

    texts, labels, splits = [], [], []
    with open(args.log_file, encoding="utf-8", errors="ignore") as f:
        for line in f:
            p = preprocess(line)
            if not p:
                continue
            # 与 preprocess 用的 BGL 格式一致：第 3 列是日期
            splits.append(assign(line.split()[2], args.val_start, args.gap_start, args.test_start))
            texts.append(p[0])
            labels.append(p[1])
    splits = np.array(splits, dtype=np.int8)
    labels = np.array(labels, dtype=bool)

    seen = {t for t, s in zip(texts, splits) if s in (0, 1)}
    unseen = np.array([t not in seen for t in texts], dtype=bool)
    np.save(f"{args.prefix}_split.npy", splits)
    np.save(f"{args.prefix}_unseen.npy", unseen)

    print(f"共 {len(texts)} 条日志，{len(set(texts))} 种不同文本")
    for s in (0, 1, -1, 2):
        idx = splits == s
        print(f"  {SPLIT_NAMES[s]}：{idx.sum()} 条，{len({t for t, k in zip(texts, idx) if k})} 种文本，异常 {labels[idx].mean():.2%}")
    test = splits == 2
    tu = test & unseen
    print(f"测试集中未见文本：{tu.sum()} 条（占测试集 {tu.sum() / test.sum():.2%}），"
          f"{len({t for t, k in zip(texts, tu) if k})} 种，其中异常 {labels[tu].sum()} 条（占测试集异常 {labels[tu].sum() / max(labels[test].sum(), 1):.2%}）")

    # "查表"基线：训练集里每种文本取多数标签；没见过的文本一律判正常。不用任何嵌入和上下文
    votes = defaultdict(Counter)
    for t, y, s in zip(texts, labels, splits):
        if s == 0:
            votes[t][y] += 1
    mixed = sum(1 for c in votes.values() if len(c) == 2)
    pred = np.array([votes[t].most_common(1)[0][0] if t in votes else False for t in texts], dtype=bool)
    print(f"训练集里同时带正常和异常标签的文本：{mixed} 种")
    print(f"查表基线 F1：测试集全部 {f1_score(pred[test], labels[test]):.2%}，"
          f"已见文本 {f1_score(pred[test & ~unseen], labels[test & ~unseen]):.2%}，未见文本 {f1_score(pred[tu], labels[tu]):.2%}")


if __name__ == "__main__":
    main()
