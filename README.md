# Inference improvements

Experiments in reducing the cost of language model inference. Each folder contains a runnable reference implementation and a comparison with a baseline.

## [Fixed-memory clustered attention](fixed-memory-clustered-attention/)

How much of an attention head's history can we replace with running statistics? This experiment keeps recent tokens and a small set of outliers intact, then summarizes the rest in a fixed number of clusters. It compares the result against dense softmax attention and includes a case where the approximation fails.

Run from the repository root with Python 3.10 or later. The experiment uses only the standard library.

```sh
python3 fixed-memory-clustered-attention/constant_attention.py
```

The current results measure approximation error on synthetic vectors. GPU throughput and language model quality remain unmeasured.
