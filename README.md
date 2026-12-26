# Inference improvements

[Fixed-memory clustered attention](fixed-memory-clustered-attention/) approximates one attention head without reading the full history. It keeps recent tokens and a few outliers, then groups older keys and values into a fixed number of clusters.

What gets lost when a cluster stores one mean value? In a synthetic test, tracking how values vary with keys cut the mean error against dense attention from 0.02199 to 0.00010. In a [second test](fixed-memory-clustered-attention/#when-the-cache-misses-the-relevant-key), changing one coordinate of the query raised the error from nearly zero to 0.84.

## Run both experiments

Use Python 3.10 or later. The code uses only the standard library.

```sh
python3 fixed-memory-clustered-attention/constant_attention.py
```

These tests measure the error in one head's output. We haven't measured generation speed or language model accuracy.

[Contribute an experiment](CONTRIBUTING.md) · [Report a security issue](SECURITY.md)
