# QTyBERT 复现与纯 CPU 静态蒸馏日志表示

[English](README.md) | **中文**

本仓库包含两部分工作：

1. 按论文描述，从零复现 QTyBERT（论文没有公开代码）。
2. 提出并初步验证一种纯 CPU 的新做法：把句向量模型蒸馏成"子词查找表"，没见过的日志则回退到组件和级别字段。

> **状态：初步结果。** 目前只在 BGL 的一个 50 万条子集、一套时间切分上验证过，基线对比只跑了 1 个随机种子。字段回退的设计参考过测试集的异常构成，相关数字偏乐观，需要在新数据上复测。

## 背景

原论文是 Wang 等人的 [A Comparative Study of Semantic Log Representations for Software Log-based Anomaly Detection](https://arxiv.org/abs/2604.08028)（arXiv 2026）。它比较了日志事件级异常检测中的几种语义表示，发现纯 CPU 部署时，BERT 效果好但嵌入很慢，静态词嵌入很快但效果差。论文提出的 QTyBERT 用校准量化的 TinyBERT 编码日志，再用一个小映射网络逼近 BERT 的向量空间。

## 仓库内容

| 文件 | 作用 |
| --- | --- |
| `log2vec.py` | 静态词嵌入（Word2Vec / GloVe / FastText），Drain 解析 + TF-IDF 加权平均 |
| `bert2vec.py` | BERT 均值池化嵌入（论文的 BERT 基线） |
| `qtybert.py` | QTyBERT 复现：SysBE（ONNX 静态量化）+ CroSysEh（残差低秩映射） |
| `make_split.py` | 按日期切分训练/验证/间隔/测试，标出"未见文本"，打印查表基线 |
| `bert_cache.py` | 任意编码器 + 缓存，按部署顺序模拟并计时 |
| `student.py` | 新方法：词表蒸馏 + 无标签日志微调的静态学生 |
| `add_fields.py` | 拼接"组件 + 级别"独热特征，打印查表与字段回退基线 |
| `train_detectors.py` | 8 种检测器（MLP、RNN、GRU、LSTM、AttBiLSTM、CNN、TCN、TransEnc），支持文本 dropout 与未见门控 |
| `gen_demo_bgl.py` | 生成合成演示日志，用于在没有真实数据时跑通流程 |
| `results/` | 各实验的原始输出 |

## 复现 QTyBERT

实现完全依据论文文字，论文没写清楚的细节（量化哪 20% 的线性层、维度不一致时残差怎么接等）在代码注释里说明了取舍。

在下面的切分上，复现的 QTyBERT 每条嵌入 0.52 ms，模型约 52.5 MB。8 个检测器的 F1 在 89.76%–90.02% 之间，与 BERT 的 89.90%–90.05% 基本持平，和论文"效果与 BERT 相当"的结论一致。

## 关键发现

在这套切分上，各种表示的成绩基本来自"记住见过的文本"：

- **日志高度重复。** 预处理后，50 万条日志只有 8,059 种不同文本（1.6%）。只要加缓存，BERT 每条就从 12.44 ms 降到 0.083 ms，而论文没有把这一项作为基线。
- **查表就接近 BERT。** 训练集里没有一种文本同时带两种标签。直接查训练集标签的基线 F1 为 89.45%，8 个检测器配 BERT 都在 90% 左右。
- **未见文本上所有表示都只有约 10%。** 测试集有 17.6% 的日志是训练时没见过的文本，其中 1,082 条异常里有 1,024 条是同一种新告警 KERNREC。在 BERT、bge-small、QTyBERT 和静态学生的向量里，它最近的训练文本都是 `kernel fatal rts bad message header ...`，而这条在训练段出现 1,087 次、全部标为正常。

## 新方法

1. **词表蒸馏。** 把教师模型 [bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) 词表里的 30,522 个子词逐个编码，得到查找表初值，思路同 [Model2Vec](https://github.com/MinishLab/model2vec)。
2. **无标签微调。** 用训练段和验证段的文本（含随机删词、截断的变体）让教师给目标向量，学生学习子词向量和每个子词的权重。损失为均方误差加批内相似度分布的关系损失。
3. **上线查表。** 切词、查表、加权平均、归一化，不跑 Transformer。
4. **字段回退。** 检测器输入为文本向量加"组件 + 级别"独热特征。训练时每条日志以 30% 概率清零文本向量；测试时不在训练文本表里的日志清零文本向量，阈值按异常权重 w 换算为 w/(1+w)。

## 实验结果

**数据与切分：** BGL 50 万条（2005-08-26 至 2005-11-03）。截至 9 月 24 日为训练段（308,976 条），之后一周为验证段，再空一周丢弃，10 月 9 日起为测试段（131,231 条，异常 4.33%）。环境为 10 核 Mac，8 线程，只用 CPU。

**每条日志的嵌入耗时：**

| 方法 | 不用缓存 | 加缓存（摊销） |
| --- | --- | --- |
| BERT-base | 12.44 ms | 0.083 ms |
| bge-small（教师） | 1.37 ms | 0.011 ms |
| QTyBERT（复现） | 0.52 ms | — |
| 静态学生 | 0.032 ms | 0.0005 ms |

缓存按时间顺序每次到达 1,000 条，命中率 99.46%。静态学生多次运行在 0.023–0.056 ms 之间；QTyBERT 用的是它自己脚本的计时方式，与其余几行不完全一致。BERT 这一行来自控制台输出，可用 `bert_cache.py` 复现。

**检测 F1（MLP 检测器，%）：**

| 表示 | 全部测试集 | 未见文本 |
| --- | --- | --- |
| 查表（不用向量） | 89.45 | 0.00 |
| Word2Vec | 37.85 | 0.73 |
| QTyBERT | 90.02 | 9.34 |
| 静态学生 | 89.97 | 9.67 |
| BERT | 90.05 | 9.84 |
| 查表 + 字段回退（不用向量） | 97.50 | 88.13 |
| 静态学生 + 字段回退 | 97.52 | 88.13 |

最后两行几乎相同，说明 F1 的提升来自字段回退，而不是向量。Word2Vec 在 8 个检测器中有 7 个的 F1 约为 38%，只有 CNN 达到 89.43%。其他检测器的结果见 `results/`。

## 局限

- 只有一个数据集的一套切分，训练段与测试段只隔一周，远小于论文的 4–6 个月。
- 未见文本的指标几乎只取决于 KERNREC 一种文本，它在测试集里是一天内的一次爆发。
- 字段回退依赖 BGL 中 `KERNEL|FATAL` 绝大多数是异常这一规律，换到其他系统未必成立。
- 门控后 MLP 在 3 个种子下结果相同，但 GRU 与 TransEnc 波动很大（见 `results/bgl500k_student_fields_gate.txt`），原因还没查明。
- 关系损失没有带来可测的收益：留出文本上学生与教师的 Spearman 相关为 0.972，只用均方误差时为 0.975。

## 如何运行

依赖用 [uv](https://github.com/astral-sh/uv) 按需安装，每个脚本开头的文档字符串给出了完整命令。

1. 从 [LogHub](https://github.com/logpai/loghub) 下载 BGL，把 `BGL.log` 放到 `data/BGL/`，截出本文使用的子集：

   ```bash
   sed -n '3195001,3695000p' data/BGL/BGL.log > data/BGL/bgl_500k.log
   ```

2. 切分并标出未见文本：

   ```bash
   uv run --python 3.12 --with drain3 --with scikit-learn make_split.py data/BGL/bgl_500k.log --prefix data/BGL/bgl500k --val-start 2005.09.25 --gap-start 2005.10.02 --test-start 2005.10.09
   ```

3. 生成向量（BERT 加缓存 / 静态学生 / QTyBERT），命令见 `bert_cache.py`、`student.py`、`qtybert.py` 的文档字符串。

4. 拼接字段特征并训练带门控的检测器：

   ```bash
   uv run --python 3.12 --with drain3 --with scikit-learn add_fields.py data/BGL/bgl_500k.log --split data/BGL/bgl500k_split.npy --unseen data/BGL/bgl500k_unseen.npy --embeddings data/BGL/bgl500k_student.npy --out data/BGL/bgl500k_student_fields.npy
   ```

   ```bash
   uv run --python 3.12 --with torch --with numpy train_detectors.py data/BGL/bgl500k_student_fields.npy data/BGL/bgl500k_student_fields_labels.npy --split data/BGL/bgl500k_split.npy --unseen data/BGL/bgl500k_unseen.npy --models MLP,GRU,TransEnc --text-dims 384 --text-dropout 0.3 --gate-unseen
   ```

## 参考

- Wang 等，[A Comparative Study of Semantic Log Representations for Software Log-based Anomaly Detection](https://arxiv.org/abs/2604.08028)，arXiv 2026
- Le、Zhang，[Log-based Anomaly Detection Without Log Parsing](https://arxiv.org/abs/2108.01955)，ASE 2021
- Landauer 等，[A Critical Review of Common Log Data Sets Used for Evaluation of Sequence-Based Anomaly Detection Techniques](https://dl.acm.org/doi/10.1145/3660768)，FSE 2024
- MinishLab，[Model2Vec](https://github.com/MinishLab/model2vec)
- Park 等，[Relational Knowledge Distillation](https://arxiv.org/abs/1904.05068)，CVPR 2019
- Zhu 等，[Loghub: A Large Collection of System Log Datasets for AI-driven Log Analytics](https://arxiv.org/abs/2008.06448)，ISSRE 2023
