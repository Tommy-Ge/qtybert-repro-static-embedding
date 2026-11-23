"""
方向一：静态学生 —— 把句向量模型（教师）蒸馏成"子词 → 向量"的查找表，再用日志微调

思路（参考 Model2Vec / Tokenlearn、Luxical）：
  1. 词表蒸馏：教师词表里每个子词单独过一遍教师，得到它的向量，作为查找表的初始值
     （不需要任何日志；没在训练日志里出现过的子词也有一个合理的向量，这是对未见文本泛化的来源）
  2. 微调：用训练段 + 验证段的无标签日志（外加随机删词、截断得到的变体）让教师给出目标向量，
     训练学生 = 子词向量的加权平均（每个子词一个可学习的权重，类似自动学出来的 TF-IDF），
     可选再接一个小的残差 MLP（类似 Luxical）
     损失 = 均方误差（逐条贴近教师） + λ · 关系损失（批内两两相似度的分布贴近教师）
     加关系损失是因为论文表 3 发现：对下游有用的是"谁和谁近"的结构，而不是具体数值
  3. 部署：WordPiece 切词 → 查表 → 加权平均 → (MLP) → 归一化，纯 numpy，不跑 Transformer
     前面再套一层缓存，计时方式与 bert_cache.py 完全相同

全程不用任何标签，也不碰测试段的日志。

运行（教师默认 bge-small，需先下载到本地缓存）：
  uv run --python 3.12 --with torch --with transformers --with scipy --with drain3 --with scikit-learn \
      student.py data/BGL/bgl_500k.log --split data/BGL/bgl500k_split.npy --out data/BGL/bgl500k_student.npy
  消融：--epochs 0（只做词表蒸馏）  --rel-weight 0（只用均方误差）  --mlp-hidden 384（加 MLP）
"""

import argparse
import os
import random
import time

import numpy as np
import torch
from scipy.stats import spearmanr
from torch import nn
from transformers import AutoModel, AutoTokenizer

from bert2vec import embed
from bert_cache import read_split_texts, run_cached


# ---------- 第 1 步：词表蒸馏 ----------
@torch.no_grad()
def distill_vocab(tokenizer, model, pooling, batch_size=512):
    """每个子词单独组成 [CLS] 子词 [SEP] 过一遍教师，用与教师相同的池化方式取向量"""
    vocab_size = tokenizer.vocab_size
    vectors = []
    for i in range(0, vocab_size, batch_size):
        ids = torch.arange(i, min(i + batch_size, vocab_size))
        input_ids = torch.stack([torch.full_like(ids, tokenizer.cls_token_id), ids, torch.full_like(ids, tokenizer.sep_token_id)], 1)
        hidden = model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids)).last_hidden_state
        v = hidden[:, 0] if pooling == "cls" else hidden.mean(1)
        vectors.append(nn.functional.normalize(v, dim=-1).numpy())
    return np.concatenate(vectors).astype(np.float32)


# ---------- 第 2 步：训练数据（无标签日志 + 增强变体） ----------
def augment(text, rng):
    words = text.split()
    if len(words) < 3:
        return text
    if rng.random() < 0.5:  # 随机删掉约 20% 的词
        kept = [w for w in words if rng.random() > 0.2]
        return " ".join(kept or words[:1])
    lo = rng.randrange(0, len(words) // 2)  # 随机截取一段连续的词
    return " ".join(words[lo : lo + rng.randrange(len(words) // 2, len(words) + 1)])


class StaticStudent(nn.Module):
    def __init__(self, init_vectors, mlp_hidden):
        super().__init__()
        self.emb = nn.Embedding.from_pretrained(torch.from_numpy(init_vectors), freeze=False, padding_idx=0)
        self.log_w = nn.Embedding(len(init_vectors), 1)  # 每个子词的权重 exp(log_w)，初始全为 1
        nn.init.zeros_(self.log_w.weight)
        self.mlp = None
        if mlp_hidden:
            d = init_vectors.shape[1]
            self.mlp = nn.Sequential(nn.Linear(d, mlp_hidden), nn.ReLU(), nn.Linear(mlp_hidden, d))
            nn.init.zeros_(self.mlp[2].weight)  # 残差分支从 0 开始，训练前与纯查找表完全一致
            nn.init.zeros_(self.mlp[2].bias)

    def forward(self, ids, mask):
        w = self.log_w(ids).squeeze(-1).exp() * mask
        pooled = (w.unsqueeze(-1) * self.emb(ids)).sum(1) / w.sum(1, keepdim=True)
        if self.mlp is not None:
            pooled = pooled + self.mlp(pooled)
        return nn.functional.normalize(pooled, dim=-1)


def token_ids(tokenizer, texts, max_length):
    """不加 [CLS]/[SEP]：静态学生只对真实子词做加权平均"""
    return tokenizer(texts, add_special_tokens=False, truncation=True, max_length=max_length)["input_ids"]


def pad(id_lists):
    n = max(len(x) for x in id_lists)
    ids = torch.zeros(len(id_lists), n, dtype=torch.long)
    for i, x in enumerate(id_lists):
        ids[i, : len(x)] = torch.tensor(x)
    return ids, (ids != 0).float()


def relational_loss(s, t, tau):
    """批内两两相似度（去掉对角线）在教师和学生之间的 KL 散度"""
    eye = torch.eye(len(s), dtype=torch.bool)
    log_p_s = nn.functional.log_softmax((s @ s.T / tau).masked_fill(eye, -1e9), dim=1)
    p_t = nn.functional.softmax((t @ t.T / tau).masked_fill(eye, -1e9), dim=1)
    return nn.functional.kl_div(log_p_s, p_t, reduction="batchmean")


def train(student, ids_list, targets, epochs, lr, batch_size, rel_weight, tau):
    targets = torch.from_numpy(targets)
    opt = torch.optim.Adam(student.parameters(), lr=lr)
    for epoch in range(epochs):
        totals = np.zeros(2)
        for idx in torch.randperm(len(ids_list)).split(batch_size):
            ids, mask = pad([ids_list[i] for i in idx])
            s, t = student(ids, mask), targets[idx]
            mse = ((s - t) ** 2).sum(-1).mean()
            rel = relational_loss(s, t, tau) if rel_weight else torch.zeros(())
            loss = mse + rel_weight * rel
            opt.zero_grad()
            loss.backward()
            opt.step()
            totals += np.array([mse.item(), rel.item()]) * len(idx)
        if epoch % 5 == 0 or epoch == epochs - 1:
            mse, rel = totals / len(ids_list)
            print(f"  第 {epoch + 1:>3} 轮  均方误差 {mse:.4f}  关系损失 {rel:.4f}")
    return student.eval()


@torch.no_grad()
def agreement(student, ids_list, targets):
    """学生与教师的一致程度：逐条余弦相似度，以及两两相似度的 Spearman 相关（对应论文表 3）"""
    ids, mask = pad(ids_list)
    s = student(ids, mask).numpy()
    cos = (s * targets).sum(1).mean()
    iu = np.triu_indices(len(s), 1)
    rho = spearmanr((s @ s.T)[iu], (targets @ targets.T)[iu]).statistic
    return cos, rho


# ---------- 第 3 步：部署用的 numpy 编码器 ----------
class NumpyStudent:
    def __init__(self, student, tokenizer, max_length):
        self.E = student.emb.weight.detach().numpy()
        self.w = student.log_w.weight.detach().exp().squeeze(-1).numpy()
        self.mlp = None
        if student.mlp is not None:
            l1, l2 = student.mlp[0], student.mlp[2]
            self.mlp = [p.detach().numpy() for p in (l1.weight.T, l1.bias, l2.weight.T, l2.bias)]
        self.tokenizer, self.max_length = tokenizer, max_length

    def __call__(self, texts):
        id_lists = token_ids(self.tokenizer, texts, self.max_length)
        lengths = np.array([len(x) for x in id_lists])
        assert lengths.min() > 0, "有文本切词后为空"
        ids = np.concatenate(id_lists)
        starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
        w = self.w[ids]
        # 每条日志：子词向量按权重求和 ÷ 权重和
        pooled = np.add.reduceat(w[:, None] * self.E[ids], starts) / np.add.reduceat(w, starts)[:, None]
        if self.mlp is not None:
            w1, b1, w2, b2 = self.mlp
            pooled = pooled + np.maximum(pooled @ w1 + b1, 0) @ w2 + b2
        return (pooled / np.linalg.norm(pooled, axis=1, keepdims=True)).astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("log_file")
    parser.add_argument("--split", required=True, help="make_split.py 生成的 *_split.npy；只用训练段和验证段的文本训练")
    parser.add_argument("--teacher", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--pooling", choices=["mean", "cls"], default="cls", help="教师的池化方式；bge 用 cls")
    parser.add_argument("--workdir", default="student_model", help="缓存词表蒸馏结果和教师目标向量，消融时不用重算")
    parser.add_argument("--n-aug", type=int, default=3, help="每条训练文本额外生成几个增强变体")
    parser.add_argument("--epochs", type=int, default=30, help="0 表示只做词表蒸馏，不微调")
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--rel-weight", type=float, default=1.0, help="关系损失的权重 λ；0 表示只用均方误差")
    parser.add_argument("--tau", type=float, default=0.05, help="关系损失的温度")
    parser.add_argument("--mlp-hidden", type=int, default=0, help="残差 MLP 的隐层宽度；0 表示不加")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    os.environ.setdefault("RAYON_NUM_THREADS", str(args.threads))  # 快速分词器的线程数
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.workdir, exist_ok=True)
    texts, labels, splits = read_split_texts(args.log_file, args.split)
    tokenizer = AutoTokenizer.from_pretrained(args.teacher)
    tag = args.teacher.replace("/", "_")

    vocab_path = os.path.join(args.workdir, f"{tag}_vocab.npy")
    if os.path.exists(vocab_path):
        init = np.load(vocab_path)
    else:
        print("[1/3] 词表蒸馏")
        teacher = AutoModel.from_pretrained(args.teacher).eval()
        start = time.perf_counter()
        init = distill_vocab(tokenizer, teacher, args.pooling)
        np.save(vocab_path, init)
        print(f"  {init.shape[0]} 个子词 → {init.shape} 查找表，耗时 {time.perf_counter() - start:.1f} 秒")

    rng = random.Random(args.seed)
    base = sorted({t for t, s in zip(texts, splits) if s in (0, 1)})
    rng.shuffle(base)
    n_hold = max(200, len(base) // 20)  # 留出 5% 的文本，只用来看学生和教师有多一致
    held, fit = base[:n_hold], base[n_hold:]
    corpus = sorted(set(fit) | {augment(t, rng) for t in fit for _ in range(args.n_aug)})
    target_path = os.path.join(args.workdir, f"{tag}_targets_aug{args.n_aug}_seed{args.seed}.npz")
    if os.path.exists(target_path):
        saved = np.load(target_path, allow_pickle=True)
        assert list(saved["corpus"]) == corpus + held, "缓存的教师目标与当前训练文本不一致，请删掉后重算"
        targets = saved["targets"]
    else:
        print(f"[2/3] 教师给 {len(corpus)} 条训练文本（{len(fit)} 条原文 + 增强变体）和 {len(held)} 条留出文本生成目标向量")
        teacher = AutoModel.from_pretrained(args.teacher).eval()
        start = time.perf_counter()
        targets = embed(corpus + held, tokenizer, teacher, "cpu", 64, args.max_length, args.pooling)
        np.savez(target_path, corpus=np.array(corpus + held, dtype=object), targets=targets)
        print(f"  耗时 {time.perf_counter() - start:.1f} 秒")
    fit_targets, held_targets = targets[: len(corpus)], targets[len(corpus) :]

    student = StaticStudent(init, args.mlp_hidden)
    held_ids = token_ids(tokenizer, held, args.max_length)
    cos, rho = agreement(student, held_ids, held_targets)
    print(f"  微调前：留出文本上与教师的余弦 {cos:.4f}，两两相似度 Spearman {rho:.4f}")
    if args.epochs:
        print(f"[3/3] 微调学生（λ={args.rel_weight}，MLP 隐层 {args.mlp_hidden}）")
        start = time.perf_counter()
        student = train(student, token_ids(tokenizer, corpus, args.max_length), fit_targets,
                        args.epochs, args.lr, args.batch_size, args.rel_weight, args.tau)
        print(f"  耗时 {time.perf_counter() - start:.1f} 秒")
        cos, rho = agreement(student, held_ids, held_targets)
        print(f"  微调后：留出文本上与教师的余弦 {cos:.4f}，两两相似度 Spearman {rho:.4f}")
    n_params = sum(p.numel() for p in student.parameters())
    print(f"  学生参数 {n_params / 1e6:.1f}M（FP32 约 {n_params * 4 / 1e6:.0f} MB）\n")

    run_cached(texts, labels, splits, NumpyStudent(student, tokenizer, args.max_length), args.out, seed=args.seed)


if __name__ == "__main__":
    main()
