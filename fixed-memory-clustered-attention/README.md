# Fixed-memory clustered attention

[Implementation](constant_attention.py) · [Tests](test_attention.py)

This experiment approximates one causal softmax attention head. It keeps a fixed number of tokens and summarizes the rest in clusters. The work per query stays bounded as the history grows.

On one synthetic stream, storing the covariance between values and keys cut mean output error from 0.02199 to 0.00010. On another, changing one query coordinate raised the error from nearly zero to 0.84.

## Run the experiment

Run these commands here with Python 3.10 or later and assertions enabled. They use only the standard library.

```sh
python3 constant_attention.py
python3 -m unittest -v
```

The first command runs regression checks and prints both experiments. The tests also check that the cache stays within its budget over 100,000 entries.

## What the cache stores

- The cache keeps the first `sinks` entries and the latest `window` entries after them.
- Among older entries, it reserves up to `exceptions` slots for key and value pairs whose keys have the largest Euclidean distance to their nearest fixed center.
- Each remaining entry joins the cluster at its nearest center. Each cluster tracks its count, radius, mean key and value, key ranges and variances by coordinate, and selected covariance columns.

Each query scores the individual entries and one estimate per nonempty cluster. The cache never rereads the original stream.

### Example

```python
from constant_attention import FixedAttention

head = FixedAttention(
    centers=[[-1.0, 0.0], [1.0, 0.0]],
    dv=1, window=1, exceptions=0, rank=2,
)
head.push([-1.0, 0.0], [0.2])
head.push([-0.9, 0.1], [0.4])
head.push([1.0, 0.0], [0.8])
output, error_bound = head.read([1.0, 0.0])
print(output, error_bound)
```

The first two keys share a cluster. The third stays in the window. The output is about 0.63362.

Choose the centers before the first update. If the model uses rotary position embeddings, rotate each key and query at its original position. `read` scales the query internally. Push the current key and value before calling `read` to include the current token.

## How covariance changes the estimate

Let $x=q/\sqrt d$ and $z=x^\top k$. Within a cluster of $n$ entries, the code approximates $e^z$ with a line $L(z)=A+Bz$. Let $g=A+B x^\top\bar k$. With all covariance columns, the cluster contributes the following unnormalized mass and conditional output.

$$
\widehat Z = n g, \qquad
\widehat y = \bar v + \frac{B}{g} \operatorname{Cov}(v,k) x.
$$

With `rank=0`, each cluster returns its mean value. With `rank=r`, the correction uses the first $r$ key coordinates. The default keeps all coordinates.

The code uses the tangent at the mean score. With `adaptive=True`, the default, it also tests the chord across a conservative score interval. It picks the line with the smaller local error bound. The chord fits both endpoints exactly but can miss scores between them.

## Results

The first test compares the tangent approximation with dense attention on 4,096 entries and 64 queries. It uses eight centers, four initial entries, a window of 128 and 32 reserve slots. The generator deliberately ties values to the first four key coordinates, which favors this choice of columns.

| Covariance columns | Mean Euclidean error | Maximum Euclidean error |
| ---: | ---: | ---: |
| 0 | 0.02199330 | 0.04306195 |
| 2 | 0.01381523 | 0.03395035 |
| 4 | 0.00077218 | 0.00198202 |
| 8 | 0.00010230 | 0.00033245 |

### When the cache misses the relevant key

The second test places 33 rare keys before 4,096 distractors. The 32 keys farthest from the center all score zero on the first query. A reserve of 32 therefore misses the one rare key that matters.

| Scores | Reserve | Method | Estimated output | Dense output |
| --- | ---: | --- | ---: | ---: |
| 0, 20 | 32 | Tangent | -0.98982851 | 0.99998298 |
| 0, 20 | 33 | Tangent | 0.99998298 | 0.99998298 |
| 0, 20 | 0 | Adaptive | 0.99998298 | 0.99998298 |
| 0, 15, 20 | 0 | Adaptive | 0.14285714 | 0.98659751 |

The last two rows use the same cache. Changing one query coordinate adds a third score. The error bound rises to 2.0, the largest possible error for these scalar values.

## Cost and limits

Let $S$, $W$ and $E$ denote the initial, window and reserve budgets. For $C$ centers, key width $d$, value width $d_v$ and $r$ covariance columns, storage and worst-case work per update and query share the same bound.

$$
O\big((S+W+E)(d+d_v)+C(d+d_v(1+r))\big).
$$

This cost stays constant in stream length for fixed budgets, dimensions and arithmetic precision. Only the dense reference needs the full history.

`error_bound` bounds the Euclidean error for one head and one query on a fixed stream under real arithmetic. It excludes floating-point rounding and errors that accumulate across layers or generated tokens. These synthetic tests measure neither language-model quality nor wall-clock speed.

## Related work

- [Transformer-VQ](https://arxiv.org/abs/2309.16354) groups quantized keys with a fixed codebook.
- [MomentKV](https://arxiv.org/abs/2606.01563) estimates the contribution of evicted entries using statistics that include the covariance between values and keys.
