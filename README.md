# QTyBERT Reproduction and CPU-only Distilled Static Log Representations

**English** | [中文](README.zh-CN.md)

This repository contains two pieces of work:

1. A from-scratch reproduction of QTyBERT based on the paper's description (the paper has no public code).
2. A new CPU-only approach, with preliminary validation: distil a sentence-embedding model into a "subword lookup table", and fall back to the component and level fields for logs never seen before.

> **Status: preliminary results.** So far this has been validated only on one 500k-line subset of BGL with a single time-based split, and the baseline comparison was run with only 1 random seed. The design of the field fallback was informed by the anomaly composition of the test set, so the related numbers are optimistic and need to be re-tested on new data.

## Background

The original paper is Wang et al., [A Comparative Study of Semantic Log Representations for Software Log-based Anomaly Detection](https://arxiv.org/abs/2604.08028) (arXiv 2026). It compares several semantic representations for event-level log anomaly detection and finds that, for CPU-only deployment, BERT works well but embeds slowly, while static word embeddings are fast but perform poorly. Its proposed QTyBERT encodes logs with a calibration-quantised TinyBERT and then uses a small mapping network to approximate BERT's vector space.

## Repository contents

| File | Purpose |
| --- | --- |
| `log2vec.py` | Static word embeddings (Word2Vec / GloVe / FastText): Drain parsing + TF-IDF-weighted average |
| `bert2vec.py` | BERT mean-pooled embeddings (the paper's BERT baseline) |
| `qtybert.py` | QTyBERT reproduction: SysBE (ONNX static quantisation) + CroSysEh (residual low-rank mapping) |
| `make_split.py` | Date-based train / validation / gap / test split; marks "unseen texts"; prints the lookup baseline |
| `bert_cache.py` | Any encoder + a cache, simulated and timed in deployment order |
| `student.py` | New method: static student via vocabulary distillation + fine-tuning on unlabelled logs |
| `add_fields.py` | Concatenates one-hot "component + level" features; prints the lookup and field-fallback baselines |
| `train_detectors.py` | 8 detectors (MLP, RNN, GRU, LSTM, AttBiLSTM, CNN, TCN, TransEnc), with text dropout and unseen-text gating |
| `gen_demo_bgl.py` | Generates synthetic demo logs to run the pipeline without real data |
| `results/` | Raw outputs of each experiment |

## Reproducing QTyBERT

The implementation follows the paper's text exactly. Details the paper leaves unclear (which 20% of linear layers are quantised, how the residual is connected when dimensions differ, etc.) are explained, along with the choices made, in code comments.

On the split below, the reproduced QTyBERT takes 0.52 ms per embedding and the model is about 52.5 MB. The F1 of the 8 detectors ranges from 89.76% to 90.02%, essentially on par with BERT's 89.90%–90.05%, consistent with the paper's conclusion that it performs comparably to BERT.

## Key findings

On this split, the scores of all representations come almost entirely from "remembering texts already seen":

- **Logs are highly repetitive.** After preprocessing, the 500k logs contain only 8,059 distinct texts (1.6%). Simply adding a cache cuts BERT from 12.44 ms to 0.083 ms per log, yet the paper does not include this as a baseline.
- **A lookup table nearly matches BERT.** No text in the training set carries both labels. Directly looking up the training label gives an F1 of 89.45%, while all 8 detectors with BERT are around 90%.
- **On unseen texts, every representation scores only about 10%.** 17.6% of test logs are texts never seen in training, and 1,024 of the 1,082 anomalies among them are a single new alert type, KERNREC. In the vectors of BERT, bge-small, QTyBERT and the static student alike, its nearest training text is `kernel fatal rts bad message header ...`, which appears 1,087 times in the training period, all labelled normal.

## New method

1. **Vocabulary distillation.** Encode each of the 30,522 subwords in the vocabulary of the teacher model [bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) to initialise the lookup table, following the same idea as [Model2Vec](https://github.com/MinishLab/model2vec).
2. **Unlabelled fine-tuning.** The teacher produces target vectors for texts from the training and validation periods (including variants with random word deletion and truncation), and the student learns subword vectors and a weight per subword. The loss is mean squared error plus a relational loss on the in-batch similarity distribution.
3. **Lookup at inference.** Tokenise, look up, weighted average, normalise; no Transformer is run.
4. **Field fallback.** The detector input is the text vector plus one-hot "component + level" features. During training, the text vector of each log is zeroed with 30% probability; at test time, the text vector is zeroed for logs not in the training text table, and the threshold is converted from the anomaly weight w to w/(1+w).

## Results

**Data and split:** 500k BGL lines (2005-08-26 to 2005-11-03). Up to 24 September is the training period (308,976 lines), the following week is validation, the week after is discarded as a gap, and from 9 October on is the test period (131,231 lines, 4.33% anomalies). Environment: 10-core Mac, 8 threads, CPU only.

**Embedding time per log:**

| Method | No cache | With cache (amortised) |
| --- | --- | --- |
| BERT-base | 12.44 ms | 0.083 ms |
| bge-small (teacher) | 1.37 ms | 0.011 ms |
| QTyBERT (reproduction) | 0.52 ms | — |
| Static student | 0.032 ms | 0.0005 ms |

The cache receives logs in time order, 1,000 at a time, with a 99.46% hit rate. The static student ranged from 0.023 to 0.056 ms across runs; QTyBERT is timed by its own script, which is not exactly comparable with the other rows. The BERT row comes from console output and can be reproduced with `bert_cache.py`.

**Detection F1 (MLP detector, %):**

| Representation | Full test set | Unseen texts |
| --- | --- | --- |
| Lookup (no vectors) | 89.45 | 0.00 |
| Word2Vec | 37.85 | 0.73 |
| QTyBERT | 90.02 | 9.34 |
| Static student | 89.97 | 9.67 |
| BERT | 90.05 | 9.84 |
| Lookup + field fallback (no vectors) | 97.50 | 88.13 |
| Static student + field fallback | 97.52 | 88.13 |

The last two rows are almost identical, which shows that the F1 gain comes from the field fallback, not from the vectors. Word2Vec gets an F1 of about 38% with 7 of the 8 detectors; only CNN reaches 89.43%. Results for the other detectors are in `results/`.

## Limitations

- Only one split of one dataset, and the training and test periods are only one week apart, far less than the paper's 4–6 months.
- The unseen-text metric depends almost entirely on a single text type, KERNREC, which appears as one burst within a single day in the test set.
- The field fallback relies on the BGL-specific pattern that `KERNEL|FATAL` lines are overwhelmingly anomalies, which may not hold on other systems.
- With gating, the MLP gives identical results across 3 seeds, but GRU and TransEnc fluctuate a lot (see `results/bgl500k_student_fields_gate.txt`); the cause has not been identified yet.
- The relational loss brings no measurable benefit: the student–teacher Spearman correlation on held-out texts is 0.972 with it and 0.975 with mean squared error alone.

## How to run

Dependencies are installed on demand with [uv](https://github.com/astral-sh/uv); the docstring at the top of each script gives the full command.

1. Download BGL from [LogHub](https://github.com/logpai/loghub), put `BGL.log` in `data/BGL/`, and cut out the subset used here:

   ```bash
   sed -n '3195001,3695000p' data/BGL/BGL.log > data/BGL/bgl_500k.log
   ```

2. Split the data and mark unseen texts:

   ```bash
   uv run --python 3.12 --with drain3 --with scikit-learn make_split.py data/BGL/bgl_500k.log --prefix data/BGL/bgl500k --val-start 2005.09.25 --gap-start 2005.10.02 --test-start 2005.10.09
   ```

3. Generate the vectors (BERT with cache / static student / QTyBERT); see the docstrings of `bert_cache.py`, `student.py` and `qtybert.py` for the commands.

4. Concatenate the field features and train the gated detectors:

   ```bash
   uv run --python 3.12 --with drain3 --with scikit-learn add_fields.py data/BGL/bgl_500k.log --split data/BGL/bgl500k_split.npy --unseen data/BGL/bgl500k_unseen.npy --embeddings data/BGL/bgl500k_student.npy --out data/BGL/bgl500k_student_fields.npy
   ```

   ```bash
   uv run --python 3.12 --with torch --with numpy train_detectors.py data/BGL/bgl500k_student_fields.npy data/BGL/bgl500k_student_fields_labels.npy --split data/BGL/bgl500k_split.npy --unseen data/BGL/bgl500k_unseen.npy --models MLP,GRU,TransEnc --text-dims 384 --text-dropout 0.3 --gate-unseen
   ```

## References

- Wang et al., [A Comparative Study of Semantic Log Representations for Software Log-based Anomaly Detection](https://arxiv.org/abs/2604.08028), arXiv 2026
- Le, Zhang, [Log-based Anomaly Detection Without Log Parsing](https://arxiv.org/abs/2108.01955), ASE 2021
- Landauer et al., [A Critical Review of Common Log Data Sets Used for Evaluation of Sequence-Based Anomaly Detection Techniques](https://dl.acm.org/doi/10.1145/3660768), FSE 2024
- MinishLab, [Model2Vec](https://github.com/MinishLab/model2vec)
- Park et al., [Relational Knowledge Distillation](https://arxiv.org/abs/1904.05068), CVPR 2019
- Zhu et al., [Loghub: A Large Collection of System Log Datasets for AI-driven Log Analytics](https://arxiv.org/abs/2008.06448), ISSRE 2023
