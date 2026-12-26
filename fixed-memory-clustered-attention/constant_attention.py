"""Constant-work streaming attention for one head, with a dense reference test.

Run with Python 3.10+ and no dependencies
    python3 constant_attention.py

Feed post-RoPE keys and queries, including the original positions. The public
read(q) method applies 1/sqrt(d) internally. Push the current key and value
before reading if it should be included in causal self-attention.

Only FixedAttention is the proposed stream processor. Tests retain the original
samples for dense comparison. They use synthetic vectors, not a language model.
The complexity model counts fixed-width arithmetic operations. Float sums over
an arbitrarily long stream are not exact. The bound ignores rounding error.

The row calculation uses an affine approximation L to exp(score). If D is
the mean absolute exponential error and g=mean(L)>0, replacing this bucket
adds at most 2*Vmax*D/g, weighted by its approximate attention mass, to the
output error. This follows by subtracting the numerators, then using the
true output's norm <= Vmax to account for the denominator. For either the
tangent or chord the exponential error has a single sign on the interval.
Omitting covariance columns adds the separately bounded tail penalty.
The bound can be vacuous on wide score ranges. It applies to one query
and one fixed stream, never to the rollout of a whole network.

Context and related work
  Transformer-VQ, Lingle (ICLR 2024), arXiv:2309.16354
  MomentKV, Li, Li and Lan (2026), arXiv:2606.01563
This file is an independent educational prototype.
"""
from collections import deque
from math import dist, exp, expm1, fsum, hypot, log, sqrt
from random import Random
from statistics import mean


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def combine(rows):
    # Each row consists of a log mass, local output, and normalized error bound.
    shift = max(row[0] for row in rows)
    weights = [exp(row[0] - shift) for row in rows]
    total = sum(weights)
    y = [sum(w * row[1][j] for w, row in zip(weights, rows)) / total
         for j in range(len(rows[0][1]))]
    if any(row[2] == float("inf") for row in rows):
        return y, float("inf")
    bound = sum(w * row[2] for w, row in zip(weights, rows)) / total
    return y, bound


class Bucket:
    """Streaming means and projected population cross-covariance.

    The first r coordinates indicate an orthogonal projection. To test another
    common subspace, express all queries, keys and centers in a basis whose
    first r axes span the subspace. No such rotation is assumed in the tests.
    """
    def __init__(self, center, dv, r, adaptive):
        self.center = tuple(center)
        self.n = 0.0
        self.radius = 0.0
        self.k = [0.0] * len(center)
        self.v = [0.0] * dv
        self.r = r
        self.cross = [[0.0] * r for _ in range(dv)]
        self.adaptive = adaptive
        self.lo = [float("inf")] * len(center)
        self.hi = [-float("inf")] * len(center)
        self.m2 = [0.0] * len(center)

    def add(self, k, v):
        self.n += 1.0
        self.radius = max(self.radius, dist(k, self.center))
        dk = [a - b for a, b in zip(k, self.k)]
        for j, x in enumerate(dk):
            self.k[j] += x / self.n
            self.lo[j] = min(self.lo[j], k[j])
            self.hi[j] = max(self.hi[j], k[j])
            self.m2[j] += x * (k[j] - self.k[j])
        for i, x in enumerate(v):
            self.v[i] += (x - self.v[i]) / self.n
            residual = x - self.v[i]
            for j in range(self.r):
                self.cross[i][j] += residual * dk[j]

    def row(self, x):
        # Approximate exp(z), z=x.k, by an affine function A+B*z. This
        # bucket then needs only its mean mass g=A+B*mean(z), and its
        # conditional value is mean(v)+(B/g)*Cov(v,k)*x.
        mu = dot(x, self.k)
        a = fsum(s * (l if s >= 0 else h) for s, l, h in zip(x, self.lo, self.hi))
        b = fsum(s * (h if s >= 0 else l) for s, l, h in zip(x, self.lo, self.hi))
        width = b - a
        var = [max(0.0, ss / self.n) for ss in self.m2]
        tail = hypot(*x[self.r:]) * sqrt(sum(var[self.r:]))
        # Tangent at mu. Hoeffding's lemma bounds the true/estimated mass.
        width_bound = min(max(0.0, width), 2 * self.radius * hypot(*x))
        u = width_bound / 2
        penalty = 2 * expm1(u * u / 2) if u < 37 else float("inf")
        penalty += tail
        log_g, slope = mu, 1.0
        if self.adaptive and width > 1e-10:
            # Chord through a and b. exp(z) lies below the chord. Its
            # interpolation error is <= exp(b)*(b-z)*(z-a)/2. Use the
            # reverse triangle inequality on centered coordinate variables
            # to lower bound Var(z) without storing a dense key covariance.
            sizes = [abs(s) * sqrt(t) for s, t in zip(x, var)]
            var_lower = max(0.0, 2 * max(sizes) - fsum(sizes)) ** 2
            gap = max(0.0, (b - mu) * (mu - a) - var_lower)
            t = min(1.0, max(0.0, (mu - a) / width))
            scaled = t + (1 - t) * exp(-width)
            if scaled > 1e-280:
                chord_slope = -expm1(-width) / (width * scaled)
                chord_penalty = gap / scaled + chord_slope * tail
                if chord_penalty < penalty:
                    log_g, slope, penalty = b + log(scaled), chord_slope, chord_penalty
        avg = [v + slope * dot(c, x[:self.r]) / self.n
               for v, c in zip(self.v, self.cross)]
        return log(self.n) + log_g, avg, penalty


class FixedAttention:
    """No past-token list, variable-depth index, periodic rebuild or fallback.

    Work per update + read is O((window + exceptions + sinks)*(d + dv)
      + C*(d + dv*(1+r))) for C centers, independent of stream length.
    Incoming vectors become tuples. A tie never displaces a reserved entry.
    When a larger distance arrives, it replaces the first minimum in slot order.
    """
    def __init__(self, centers, dv, window, exceptions, rank=None, sinks=0, adaptive=True):
        if not centers:
            raise ValueError("Provide at least one fixed key center")
        self.d = len(centers[0])
        self.dv = dv
        r = self.d if rank is None else rank
        if (not 0 <= r <= self.d or min(window, exceptions, sinks) < 0 or
                any(len(c) != self.d for c in centers) or min(self.d, dv) < 1):
            raise ValueError("Inconsistent dimensions or budgets")
        self.buckets = [Bucket(c, dv, r, adaptive) for c in centers]
        self.window, self.capacity, self.sink_count = window, exceptions, sinks
        self.recent, self.keep, self.sinks = deque(), [], []
        self.vmax = 0.0

    def push(self, k, v):
        if len(k) != self.d or len(v) != self.dv:
            raise ValueError("Wrong key or value dimension")
        self.vmax = max(self.vmax, hypot(*v))
        item = tuple(k), tuple(v)
        if len(self.sinks) < self.sink_count:
            self.sinks.append(item)
            return
        self.recent.append(item)
        if len(self.recent) <= self.window:
            return
        k, v = self.recent.popleft()
        b = min(self.buckets, key=lambda bucket: dist(k, bucket.center))
        entry = (dist(k, b.center), b, k, v)
        if len(self.keep) < self.capacity:
            self.keep.append(entry)
            return
        if self.capacity:
            i = min(range(self.capacity), key=lambda j: self.keep[j][0])
            if entry[0] > self.keep[i][0]:
                self.keep[i], entry = entry, self.keep[i]
        _, b, k, v = entry
        b.add(k, v)

    def read(self, q):
        """Return output and absolute Euclidean head-error bound in real arithmetic."""
        if len(q) != self.d:
            raise ValueError("Wrong query dimension")
        x = [z / sqrt(self.d) for z in q]
        rows = [(dot(x, k), v, 0.0) for k, v in self.sinks]
        rows.extend((dot(x, k), v, 0.0) for k, v in self.recent)
        rows.extend((dot(x, k), v, 0.0) for _, _, k, v in self.keep)
        rows.extend(b.row(x) for b in self.buckets if b.n)
        if not rows:
            raise ValueError("Push at least one item first")
        y, penalty = combine(rows)
        # The true output belongs to this ball. Projection cannot increase error.
        norm = hypot(*y)
        if norm > self.vmax:
            y = [a * self.vmax / norm for a in y]
        return y, self.vmax * min(2.0, penalty)


def dense(history, q):
    x = [z / sqrt(len(q)) for z in q]
    return combine([(dot(x, k), v, 0.0) for k, v in history])[0]


def validate(cache, history, q, expected):
    y, limit = cache.read(q)
    err = dist(y, expected)
    assert err <= limit + 2e-10, (err, limit)
    assert (sum(b.n for b in cache.buckets) + len(cache.keep) +
            len(cache.recent) + len(cache.sinks)) == len(history)
    assert len(cache.recent) <= cache.window and len(cache.keep) <= cache.capacity
    return err


def basis(n, i, scale):
    return [scale if j == i else 0.0 for j in range(n)]


def clustered_test():
    # Smooth local structure. The values depend on the first four coordinates
    # of the perturbations. The four-coordinate projection is favorable by design.
    rng = Random(725)
    d, dv = 8, 4
    centers = [basis(d, i, 3.0) for i in range(d)]
    data = []
    for _ in range(4096):
        c = rng.choice(centers)
        delta = [rng.uniform(-0.2, 0.2) for _ in range(d)]
        k = [a + b for a, b in zip(c, delta)]
        v = [a * 2.5 for a in delta[:dv]]
        data.append((k, v))
    queries = [[rng.gauss(0, 1) for _ in range(d)] for _ in range(64)]
    expected = [dense(data, q) for q in queries]
    print("Clustered synthetic stream, 4096 entries, 64 queries")
    for r, adaptive in ((0, False), (2, False), (4, False), (8, False), (8, True)):
        cache = FixedAttention(centers, dv, 128, 32, rank=r, sinks=4, adaptive=adaptive)
        for k, v in data:
            cache.push(k, v)
        errors = [validate(cache, data, q, ref) for q, ref in zip(queries, expected)]
        print(f"rank {r}   adaptive {adaptive!s:5}   mean L2 error {mean(errors):.8f}   max {max(errors):.8f}")


def overflow_test():
    # 32 keys score zero for this query but have a greater norm than the
    # one relevant key. The reserve ranks by distance to a single zero center.
    d = 33
    data = [([0.0]*d, [-1.0]) for _ in range(4096)]
    rare = [(basis(d, j, 21.0), [-1.0]) for j in range(32)]
    rare.append((basis(d, 32, 20.0), [1.0]))
    data = rare + data
    q = basis(d, 32, sqrt(d))
    expected = dense(data, q)
    print(f"Overflow test, 33 rare keys and 4096 distractors, dense {expected[0]:.8f}")
    for h, adaptive in ((32, False), (33, False), (32, True), (0, True)):
        cache = FixedAttention([[0.0]*d], 1, 128, h, adaptive=adaptive)
        for k, v in data:
            cache.push(k, v)
        err = validate(cache, data, q, expected)
        y, limit = cache.read(q)
        print(f"reserve {h}   adaptive {adaptive!s:5}   result {y[0]:.8f}   error {err:.8f}   bound {limit:.8f}")
        assert (err > 1.9 if h == 32 and not adaptive else err < 1e-10)

    # Same vectors, now logits can take three values (0, 15, 20). A
    # single affine approximation cannot fit all three in general.
    q[0] = 15.0 * sqrt(d) / 21.0
    expected = dense(data, q)
    y, limit = cache.read(q)
    err = validate(cache, data, q, expected)
    print(f"Three scores, reserve 0   dense {expected[0]:.8f}   result {y[0]:.8f}"
          f"   error {err:.8f}   bound {limit:.8f}")
    assert err > 0.5



def regression_checks():
    rng = Random(199)
    for rank in (0, 1, 3):
        for scale in (0.03, 0.5, 3):
            for w, h in ((0, 0), (8, 0), (0, 6), (8, 6)):
                centers = [basis(3, i, 1.0) for i in range(3)]
                cache = FixedAttention(centers, 2, w, h, rank=rank, sinks=2)
                data = []
                for i in range(60):
                    c = rng.choice(centers)
                    k = [a + scale * rng.uniform(-1, 1) for a in c]
                    v = [rng.uniform(-1, 1) for _ in range(2)]
                    cache.push(k, v)
                    data.append((k, v))
                    q = [rng.uniform(-2, 2) for _ in range(3)]
                    err = validate(cache, data, q, dense(data, q))
                    if i < w + h + 2:
                        assert err < 1e-10
    cache = FixedAttention([[1.0], [-1.0]], 1, 0, 0)
    data = [([(-1.0)**i], [rng.uniform(-1, 1)]) for i in range(500)]
    for k, v in data:
        cache.push(k, v)
    for q in ([0.0], [0.2], [-3.0], [1000.0]):
        assert validate(cache, data, q, dense(data, q)) < 1e-10
    # Both endpoints, both signs, nontrivial subsets and multiple offsets.
    for offset in (0.0, 3.0, -2.0):
        cache = FixedAttention([[0.0, 0.0]], 2, 0, 0)
        data = []
        for _ in range(750):
            k = [rng.choice([offset, offset + 4.0]), rng.random()]
            v = [rng.uniform(-1, 1), rng.uniform(-1, 1)]
            cache.push(k, v)
            data.append((k, v))
        for q in ([2.0, 0.0], [-10.0, 0.0], [45.0, 0.0]):
            assert validate(cache, data, q, dense(data, q)) < 1e-10
    print("Regression checks passed")


if __name__ == "__main__":
    regression_checks()
    clustered_test()
    overflow_test()
