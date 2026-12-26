# Fixed-memory clustered attention

[Source](constant_attention.py) · [Tests](test_attention.py)

This experiment approximates one causal softmax attention head with a fixed memory budget. It asks whether storing the relationship between keys and values helps recover the effect of older tokens.

## Reproduce the results

From this directory, run both commands with Python 3.10+ and assertions enabled.

```sh
python3 constant_attention.py
python3 -m unittest -v
```

The first command runs the regression checks and two synthetic experiments. The second checks the memory budget, exact cases, and a known failure. Neither command needs a model download or a GPU.

## What the cache keeps

1. **Exact tokens.** Keep the first `sinks` entries and the last `window` non-sink entries.
2. **Outliers.** When an entry leaves the window, find its nearest fixed center by Euclidean distance. Reserve up to `exceptions` entries with the largest such distances. An outlier can still be irrelevant to the next query.
3. **Cluster statistics.** Fold each remaining entry into exactly one cluster. Store its count, key and value means, key ranges, radius, per-coordinate key variance and selected columns of the value–key covariance.

On each read, score the exact entries and combine them with one estimate per nonempty cluster. There is no scan of past tokens or fallback to the full cache.

### Minimal example

```python
from constant_attention import FixedAttention

head = FixedAttention(centers=[[-1.0, 0.0], [1.0, 0.0]],
                      dv=1, window=1, exceptions=0, rank=2)
for key, value in [([-1.0, 0.0], [0.2]), ([-0.9, 0.1], [0.4]), ([1.0, 0.0], [0.8])]:
    head.push(key, value)
output, error_bound = head.read([1.0, 0.0])
print(output, error_bound)
```

Choose the centers before streaming. For a model with rotary embeddings, pass keys and queries after rotation at their original positions. Push the current key and value before reading to include the current token. The implementation scales the query internally.

## Why keep covariance?

Write $x=q/\sqrt{d}$ and $z=x^T k$. Within a cluster, approximate $e^z$ by an affine function $L(z)=A+Bz$. For $n$ entries, let $g=A+B x^T\bar{k}$. The estimated softmax mass and conditional output are

$$
\widehat Z = n g, \qquad
\widehat y = \bar v + \frac{B}{g} \operatorname{Cov}(v,k) x.
$$

The second term lets a query favor some values in a cluster. With `rank=0`, each cluster returns its mean value. With `rank=r`, the implementation retains the first $r$ key coordinates in the covariance. It does not learn a projection. The default keeps every coordinate.

The tangent at the mean score works well for narrow score ranges. With `adaptive=True`, the code also evaluates the chord across a conservative score interval and chooses the smaller error bound. A chord fits the exponential exactly at its two endpoints. Scores inside that interval can still produce a large error.

## Measurements

With 4,096 synthetic entries, 64 queries and eight fixed centers, the tangent approximation produced the following Euclidean errors against dense attention.

| Covariance columns | Mean error | Maximum error |
| ---: | ---: | ---: |
| 0 | 0.02199330 | 0.04306195 |
| 2 | 0.01381523 | 0.03395035 |
| 4 | 0.00077218 | 0.00198202 |
| 8 | 0.00010230 | 0.00033245 |

The generator deliberately correlates values with the first four key coordinates. This favors the chosen projection.

**Counterexample.** The second experiment puts 33 rare keys before 4,096 distractors. With no reserved outliers, the adaptive method matches dense attention to eight decimals on the two-score query. Changing the query to introduce a third score produces **0.14285714** against **0.98659751** for dense attention. The returned bound is 2.0, the maximum possible error for these scalar values.

## Cost and limits

For $S$ sinks, window $W$, reserve $E$, $C$ clusters, key width $d$, value width $d_v$ and $r$ retained columns, storage and the worst-case work of a push plus a read are both bounded by

$$
O\big((S+W+E)(d+d_v)+C(d+d_v(1+r))\big).
$$

With these parameters fixed, the streaming path uses constant space and work in the length of the history. The dense comparison in the tests retains the entire stream. Python object overhead, numerical precision and hardware performance matter in practice.

The error bound concerns one head and one fixed input stream under real arithmetic. Floating-point rounding, error propagation across layers, generation quality and wall-clock latency require separate evaluation.

## Related work

- [Transformer-VQ](https://arxiv.org/abs/2309.16354) uses a fixed codebook of quantized keys.
- [MomentKV](https://arxiv.org/abs/2606.01563) uses moments of evicted entries, including value–key covariance.
