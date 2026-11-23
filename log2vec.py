"""
用静态词嵌入把日志转成向量（复现论文 3.1.2–3.1.3 节的流程）

流程：
  1. 预处理：拼接 组件+级别+消息 → 小写 → 掩码 IP/路径 → 去掉非字母字符
  2. 用 Drain 把日志解析成模板
  3. 模板分词
  4. 查词向量（Word2Vec 现场训练；或加载预训练的 GloVe / FastText）
  5. 用 TF-IDF 加权平均，得到每条日志一个向量

运行：
  uv run --python 3.12 --with gensim --with drain3 --with scikit-learn log2vec.py sample.log
  uv run ... log2vec.py sample.log --model glove   # 预训练 GloVe（首次会下载约 376MB）
"""

import argparse
import re

import numpy as np
from drain3 import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig
from sklearn.feature_extraction.text import TfidfVectorizer

# 简单格式：日期 时间 组件 级别 消息（没有标签）
LOG_PATTERN = re.compile(r"^(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(.*)$")
# BGL 格式（LogHub 上的 BGL.log）：标签 时间戳 日期 节点 时间 节点 类型 组件 级别 消息
# 标签为 "-" 表示正常，其他（如 KERNDTLB）表示异常
BGL_PATTERN = re.compile(r"^(\S+)\s+\d+\s+\d{4}\.\d{2}\.\d{2}\s+\S+\s+\S+\s+\S+\s+\S+\s+(\S+)\s+(\S+)\s+(.*)$")


# ---------- 第 1 步：预处理 ----------
def preprocess(line):
    """返回 (预处理后的文本, 标签)；标签 1=异常，0=正常，None=没有标签"""
    line = line.strip()
    m = BGL_PATTERN.match(line)
    if m:
        raw_label, component, level, message = m.groups()
        label = 0 if raw_label == "-" else 1
    else:
        m = LOG_PATTERN.match(line)
        if not m:
            return None
        _date, _time, component, level, message = m.groups()
        label = None
    text = f"{component} {level} {message}".lower()
    # 掩码敏感变量：IP（可带端口）和文件路径
    text = re.sub(r"\b\d{1,3}(\.\d{1,3}){3}(:\d+)?\b", " ip address ", text)
    text = re.sub(r"(/[\w.\-]+)+", " file path ", text)
    # 只保留字母，其余（数字、标点）换成空格
    text = re.sub(r"[^a-z]+", " ", text)
    return " ".join(text.split()), label


# ---------- 第 2 步：Drain 解析出模板 ----------
def parse_templates(texts):
    config = TemplateMinerConfig()
    config.profiling_enabled = False
    miner = TemplateMiner(config=config)
    cluster_ids = [miner.add_log_message(t)["cluster_id"] for t in texts]
    # 全部日志都喂完后再取模板：模板会随新日志不断泛化，取最终版本
    id2template = {c.cluster_id: c.get_template() for c in miner.drain.clusters}
    return [id2template[cid] for cid in cluster_ids]


# ---------- 第 3 步：分词 ----------
def tokenize(template):
    # Drain 用 <*> 表示变量位置，它不是一个词，去掉
    return [w for w in template.split() if w != "<*>"]


# ---------- 第 4 步：词向量 ----------
def load_word_vectors(model_name, token_lists, dim):
    if model_name == "word2vec":
        from gensim.models import Word2Vec

        # 论文做法：在目标系统的日志上训练 Word2Vec
        w2v = Word2Vec(token_lists, vector_size=dim, window=5, min_count=1, epochs=50, seed=42, workers=1)
        return w2v.wv
    import gensim.downloader as api

    # 预训练模型：词表固定，日志里的生词（OOV）会查不到
    name = {"glove": "glove-wiki-gigaword-300", "fasttext": "fasttext-wiki-news-subwords-300"}[model_name]
    return api.load(name)


# ---------- 第 5 步：TF-IDF 加权平均 ----------
def embed(token_lists, wv):
    docs = [" ".join(tokens) for tokens in token_lists]
    tfidf = TfidfVectorizer(token_pattern=r"\S+", lowercase=False)
    weights = tfidf.fit_transform(docs)  # 稀疏矩阵：每行一条日志，每列一个词的 TF-IDF 权重
    vocab = tfidf.vocabulary_

    vectors = np.zeros((len(docs), wv.vector_size), dtype=np.float32)
    oov = set()
    for i, tokens in enumerate(token_lists):
        total_weight = 0.0
        for word in set(tokens):
            if word not in wv:
                oov.add(word)
                continue
            w = weights[i, vocab[word]]
            vectors[i] += w * wv[word]
            total_weight += w
        if total_weight > 0:
            vectors[i] /= total_weight
    return vectors, oov


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("log_file")
    parser.add_argument("--model", choices=["word2vec", "glove", "fasttext"], default="word2vec")
    parser.add_argument("--dim", type=int, default=300, help="仅 Word2Vec 有效；预训练模型固定 300 维")
    parser.add_argument("--out", default="embeddings.npy")
    parser.add_argument("--split", help="make_split.py 生成的 *_split.npy；给出时 Word2Vec 只用训练段和验证段的日志训练（论文做法）")
    args = parser.parse_args()

    with open(args.log_file, encoding="utf-8", errors="ignore") as f:
        parsed = [p for p in map(preprocess, f) if p]
    texts = [text for text, _ in parsed]
    labels = [label for _, label in parsed]

    templates = parse_templates(texts)
    token_lists = [tokenize(t) for t in templates]
    fit_lists = token_lists
    if args.split:
        splits = np.load(args.split)
        assert len(splits) == len(token_lists), "切分文件和日志条数不一致"
        fit_lists = [t for t, s in zip(token_lists, splits) if s in (0, 1)]
    wv = load_word_vectors(args.model, fit_lists, args.dim)
    vectors, oov = embed(token_lists, wv)

    np.save(args.out, vectors)
    print(f"共 {len(texts)} 条日志 → {len(set(templates))} 个模板 → 向量矩阵 {vectors.shape}，已保存到 {args.out}")
    if None not in labels:
        labels_out = args.out.replace(".npy", "") + "_labels.npy"
        np.save(labels_out, np.array(labels, dtype=np.int64))
        print(f"标签已保存到 {labels_out}（异常 {sum(labels)} 条，占 {sum(labels) / len(labels):.2%}）")
    print()
    for text, template, vec in list(zip(texts, templates, vectors))[:5]:
        print(f"预处理后: {text}")
        print(f"模板    : {template}")
        print(f"向量前5维: {np.round(vec[:5], 4)}\n")
    if oov:
        print(f"词表里查不到的词（OOV，共 {len(oov)} 个）: {sorted(oov)}")


if __name__ == "__main__":
    main()
