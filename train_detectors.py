"""
让"保安"（RNN、GRU、LSTM、AttBiLSTM、CNN、Transformer，外加 MLP 基线和 TCN）读日志向量，做日志事件级异常检测
（复现论文 3.1.4–3.1.6 节的流程，并在此基础上做了改进）

流程：
  1. 读入 log2vec.py 生成的向量矩阵和标签
  2. 按时间顺序切分：前 70% 训练，接着 10% 验证，最后 20% 测试（测试集在时间上晚于训练集）
  3. 切成互不重叠的固定窗口，每个窗口含 m 条连续日志
  4. 每个模型对窗口里的每一条日志都给出"正常/异常"判断（事件级）
  5. 训练时按验证集损失早停，并保留验证集上最好的那一轮
  6. 在验证集上挑一个让 F1 最高的判定阈值，代替固定的 0.5
  7. 在测试集上算 Precision / Recall / F1，并在只用 CPU 的设置下测检测延迟

相对论文的改动：MLP（不看上下文的基线）、TCN、验证集 + 早停、阈值调优。
论文原本的六个模型都还在，表里的 F1@0.5 一列对应论文用的固定阈值。

运行：
  uv run --python 3.12 --with torch --with numpy train_detectors.py embeddings.npy embeddings_labels.npy
  按日期切分并单独看未见文本（先运行 make_split.py）：
  uv run ... train_detectors.py data/BGL/bgl500k_bert.npy data/BGL/bgl500k_bert_labels.npy \
      --split data/BGL/bgl500k_split.npy --unseen data/BGL/bgl500k_unseen.npy
"""

import argparse
import copy
import time

import numpy as np
import torch
from torch import nn


# ---------- 保安们 ----------
# 输入 x 的形状都是 (批大小, 窗口长度 m, 向量维度)，输出 (批大小, m)：每条日志一个异常分数
class MLPTagger(nn.Module):
    """多层感知机：只看当前这一条日志，不看前后。用来检验"上下文到底有没有用"的基线"""

    def __init__(self, dim, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class RecurrentTagger(nn.Module):
    """RNN / GRU / LSTM：从前往后读，每读一条就给一条打分"""

    def __init__(self, cell, dim, hidden=64):
        super().__init__()
        self.rnn = {"RNN": nn.RNN, "GRU": nn.GRU, "LSTM": nn.LSTM}[cell](dim, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out).squeeze(-1)


class AttBiLSTM(nn.Module):
    """双向 LSTM（前后都看）+ 注意力（重点关注最相关的那几条）"""

    def __init__(self, dim, hidden=64):
        super().__init__()
        self.lstm = nn.LSTM(dim, hidden, batch_first=True, bidirectional=True)
        self.attn = nn.MultiheadAttention(2 * hidden, num_heads=4, batch_first=True)
        self.head = nn.Linear(2 * hidden, 1)

    def forward(self, x):
        h, _ = self.lstm(x)
        a, _ = self.attn(h, h, h)
        return self.head(h + a).squeeze(-1)


class CNNTagger(nn.Module):
    """一维卷积：用宽度为 3 的"放大镜"扫过窗口，看相邻几条日志的局部模式"""

    def __init__(self, dim, channels=64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(dim, channels, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv1d(channels, channels, kernel_size=3, padding=1), nn.ReLU(),
        )
        self.head = nn.Linear(channels, 1)

    def forward(self, x):
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        return self.head(h).squeeze(-1)


class CausalConv(nn.Module):
    """膨胀因果卷积 + 残差：只在左边补零，所以每条日志只看得到它自己和之前的日志"""

    def __init__(self, channels, dilation, kernel_size=3):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(channels, channels, kernel_size, dilation=dilation)

    def forward(self, h):  # h: (批大小, 通道数, m)
        return h + torch.relu(self.conv(nn.functional.pad(h, (self.pad, 0))))


class TCN(nn.Module):
    """时间卷积网络：膨胀率逐层翻倍（1、2、4），三层就能看到前 14 条日志，又能像 CNN 一样并行计算"""

    def __init__(self, dim, channels=64, dilations=(1, 2, 4)):
        super().__init__()
        self.proj = nn.Conv1d(dim, channels, kernel_size=1)
        self.blocks = nn.Sequential(*[CausalConv(channels, d) for d in dilations])
        self.head = nn.Linear(channels, 1)

    def forward(self, x):
        h = self.blocks(self.proj(x.transpose(1, 2))).transpose(1, 2)
        return self.head(h).squeeze(-1)


class TransEnc(nn.Module):
    """Transformer 编码器：窗口里每条日志都能直接"看到"其他所有日志"""

    def __init__(self, dim, window, d_model=64, layers=2):
        super().__init__()
        self.proj = nn.Linear(dim, d_model)
        self.pos = nn.Parameter(torch.zeros(1, window, d_model))  # 可学习的位置编码，告诉模型日志的先后顺序
        layer = nn.TransformerEncoderLayer(d_model, nhead=4, dim_feedforward=128, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x):
        h = self.encoder(self.proj(x) + self.pos[:, : x.size(1)])
        return self.head(h).squeeze(-1)


def build_model(name, dim, window):
    if name == "MLP":
        return MLPTagger(dim)
    if name in ("RNN", "GRU", "LSTM"):
        return RecurrentTagger(name, dim)
    if name == "AttBiLSTM":
        return AttBiLSTM(dim)
    if name == "CNN":
        return CNNTagger(dim)
    if name == "TCN":
        return TCN(dim)
    if name == "TransEnc":
        return TransEnc(dim, window)
    raise ValueError(f"未知模型 {name}")


# ---------- 切窗口 ----------
def make_windows(X, y, m):
    """切成互不重叠的窗口；最后不满 m 条的部分补零，并用 mask 标记哪些位置是真实日志"""
    n = len(X)
    n_win = (n + m - 1) // m
    pad = n_win * m - n
    Xp = np.concatenate([X, np.zeros((pad, X.shape[1]), dtype=X.dtype)])
    yp = np.concatenate([y, np.zeros(pad, dtype=y.dtype)])
    mask = np.concatenate([np.ones(n, dtype=bool), np.zeros(pad, dtype=bool)])
    return (
        torch.from_numpy(Xp.reshape(n_win, m, -1)).float(),
        torch.from_numpy(yp.reshape(n_win, m)).float(),
        torch.from_numpy(mask.reshape(n_win, m)),
    )


# ---------- 训练与评估 ----------
@torch.no_grad()
def predict(model, X, batch_size):
    model.eval()
    start = time.perf_counter()
    logits = torch.cat([model(xb) for xb in X.split(batch_size)])
    return logits, time.perf_counter() - start


def train(model, train_data, val_data, epochs, patience, lr, batch_size, text_dims=0, text_dropout=0.0):
    """训练到验证集损失连续 patience 轮不再下降为止，最后换回验证集上最好的那一轮，返回它是第几轮。
    text_dropout > 0 时，每条日志以这个概率把前 text_dims 维（文本向量）清零、只留后面的字段特征，
    逼模型学会"没有文本时只看组件和级别"，否则它只靠文本向量记答案，字段特征形同虚设"""
    X, y, mask = train_data
    # 异常远少于正常，给异常样本加权，避免模型偷懒全判"正常"
    pos = y[mask].sum().item()
    pos_weight = torch.tensor((mask.sum().item() - pos) / max(pos, 1))
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="none")
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best_loss, best_epoch, best_state = float("inf"), 0, None
    for epoch in range(1, epochs + 1):
        model.train()
        for idx in torch.randperm(len(X)).split(batch_size):
            xb = X[idx]
            if text_dropout:
                xb = xb.clone()
                xb[torch.rand(xb.shape[:2]) < text_dropout, :text_dims] = 0
            loss = loss_fn(model(xb), y[idx])[mask[idx]].mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        Xv, yv, mv = val_data
        val_loss = loss_fn(predict(model, Xv, batch_size)[0], yv)[mv].mean().item()
        if val_loss < best_loss:
            best_loss, best_epoch, best_state = val_loss, epoch, copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= patience:
            break
    model.load_state_dict(best_state)
    return best_epoch


def scores(pred, true):
    tp = (pred & true).sum().item()
    fp = (pred & ~true).sum().item()
    fn = (~pred & true).sum().item()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def tune_threshold(prob, true):
    """在验证集上试 0.01–0.99 的阈值，挑 F1 最高的那个。
    训练时给异常加了权重，模型会偏向多报异常，固定的 0.5 往往偏低。
    验证集完全可分时会有一整段阈值并列最高，取这一段的中间值，离两边的样本都最远"""
    grid = torch.linspace(0.01, 0.99, 99)
    f1s = np.array([scores(prob > t, true)[2] for t in grid])
    best = np.flatnonzero(f1s == f1s.max())
    return grid[best[len(best) // 2]].item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("embeddings")
    parser.add_argument("labels")
    parser.add_argument("--window", type=int, default=20, help="窗口大小 m")
    parser.add_argument("--train-ratio", type=float, default=0.8, help="前多少比例用于训练和验证，其余作测试集")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="从训练部分末尾切出多少作验证集（占全部数据的比例）")
    parser.add_argument("--epochs", type=int, default=50, help="最多训练多少轮")
    parser.add_argument("--patience", type=int, default=5, help="验证集损失连续多少轮不下降就停止")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=8, help="测试时使用的 CPU 线程数（论文比较了 4 核和 8 核）")
    parser.add_argument("--models", default="MLP,RNN,GRU,LSTM,AttBiLSTM,CNN,TCN,TransEnc")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split", help="make_split.py 生成的 *_split.npy；给出时按日期切分，忽略上面两个比例，间隔段丢弃")
    parser.add_argument("--unseen", help="make_split.py 生成的 *_unseen.npy；给出时额外报告测试集里未见文本上的 F1")
    parser.add_argument("--text-dims", type=int, default=0, help="向量前多少维是文本向量（之后是组件/级别等字段特征）")
    parser.add_argument("--text-dropout", type=float, default=0.0, help="训练时每条日志清零文本向量的概率")
    parser.add_argument("--gate-unseen", action="store_true",
                        help="测试时把未见文本（即部署时的缓存未命中）的文本向量清零，只用字段特征判断")
    args = parser.parse_args()

    X = np.load(args.embeddings).astype(np.float32)
    y = np.load(args.labels).astype(np.float32)
    assert len(X) == len(y), "向量和标签条数不一致"

    if args.split:
        # 按日期切分：0=训练，1=验证，2=测试，-1=间隔（不用）。各段内部保持时间顺序
        split = np.load(args.split)
        assert len(split) == len(X), "切分文件和向量条数不一致"
        parts = [np.flatnonzero(split == s) for s in (0, 1, 2)]
    else:
        # 按时间切分，不打乱：用过去训练、用稍晚的数据挑轮数和阈值、用最晚的数据测试
        test_start = int(len(X) * args.train_ratio)
        val_start = test_start - int(len(X) * args.val_ratio)
        parts = [np.arange(0, val_start), np.arange(val_start, test_start), np.arange(test_start, len(X))]
    unseen = np.load(args.unseen)[parts[2]] if args.unseen else None
    X_test = X[parts[2]]
    if args.gate_unseen:
        assert unseen is not None and args.text_dims, "--gate-unseen 需要同时给出 --unseen 和 --text-dims"
        X_test = X_test.copy()
        X_test[unseen, : args.text_dims] = 0
    train_data, val_data = (make_windows(X[idx], y[idx], args.window) for idx in parts[:2])
    test_data = make_windows(X_test, y[parts[2]], args.window)
    for name, idx in zip(("训练集", "验证集", "测试集"), parts):
        print(f"{name} {len(idx)} 条（异常 {y[idx].mean():.2%}）")
    if unseen is not None:
        print(f"测试集中未见文本 {unseen.sum()} 条（异常 {int(y[parts[2]][unseen].sum())} 条）；"
              f"F1(已见)/F1(未见) 分别只在这两部分日志上计算，阈值相同")
    print(f"窗口大小 m={args.window}\n")

    header = f"{'模型':<10}{'Precision':>10}{'Recall':>10}{'F1':>10}{'F1@0.5':>10}"
    if unseen is not None:
        header += f"{'F1(已见)':>10}{'F1(未见)':>10}"
    print(header + f"{'阈值':>8}{'轮数':>6}{'检测延迟(s)':>14}")
    train_threads = torch.get_num_threads()
    for name in args.models.split(","):
        torch.manual_seed(args.seed)  # 每个模型用相同的随机种子，保证可复现
        model = build_model(name, X.shape[1], args.window)
        torch.set_num_threads(train_threads)
        best_epoch = train(model, train_data, val_data, args.epochs, args.patience, args.lr, args.batch_size,
                           args.text_dims, args.text_dropout)
        Xv, yv, mv = val_data
        threshold = tune_threshold(torch.sigmoid(predict(model, Xv, args.batch_size)[0])[mv], yv[mv].bool())
        if args.gate_unseen:
            # 未见文本只剩字段特征，验证集上调出的阈值（那里文本都在）不适用。
            # 训练时异常样本加了权重 w，模型输出的几率约为真实几率的 w 倍，
            # 所以"真实概率 0.5"对应输出概率 w/(1+w)：用它作未见文本的阈值，不再调参
            Xtr, ytr, mtr = train_data
            w = (mtr.sum() - ytr[mtr].sum()).item() / max(ytr[mtr].sum().item(), 1)
            gate_threshold = w / (1 + w)
        torch.set_num_threads(args.threads)  # 模拟只有 N 核 CPU 的部署环境
        Xt, yt, mt = test_data
        logits, latency = predict(model, Xt, args.batch_size)
        prob, true = torch.sigmoid(logits)[mt], yt[mt].bool()
        if args.gate_unseen:
            # 把未见文本的概率换算到同一把尺子上：超过各自阈值的就判异常
            u = torch.from_numpy(unseen)
            prob = torch.where(u, prob - gate_threshold + threshold, prob)
        p, r, f1 = scores(prob > threshold, true)
        f1_fixed = scores(prob > 0.5, true)[2]
        row = f"{name:<10}{p:>10.2%}{r:>10.2%}{f1:>10.2%}{f1_fixed:>10.2%}"
        if unseen is not None:
            u = torch.from_numpy(unseen)
            row += f"{scores(prob[~u] > threshold, true[~u])[2]:>10.2%}{scores(prob[u] > threshold, true[u])[2]:>10.2%}"
        print(row + f"{threshold:>8.2f}{best_epoch:>6}{latency:>14.3f}")


if __name__ == "__main__":
    main()
