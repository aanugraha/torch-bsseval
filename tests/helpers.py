"""Helper functions for the tests."""

import cases
import numpy as np

TOL = cases.TIGHT_TOL_DB


def signals(n_src=2, n_chan=2, n_smp=3000, **more):
    return cases.make_signals(n_src, n_chan, n_smp, **more)


def assert_close(a, b, tol=TOL):
    for x, y in zip(a[:4], b[:4]):
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        assert x.shape == y.shape
        assert np.array_equal(np.isnan(x), np.isnan(y))
        with np.errstate(invalid="ignore"):
            d = np.abs(x - y)
        d[(x == y) | np.isnan(x)] = 0
        assert d.max(initial=0) <= tol, d.max()
    if len(a) > 4:
        assert np.array_equal(a[4], b[4])


def three_estimates(ref, est, seed=1):
    rng = np.random.RandomState(seed)
    return {
        "first": est,
        "second": 0.7 * est + 0.3 * np.roll(ref, 1, axis=0) + 0.1 * rng.randn(*ref.shape),
        3: ref + 0.5 * rng.randn(*ref.shape),
    }


def make_batch(n_items=3, n_src=2, n_chan=2, n_smp=1500, **more):
    pairs = [cases.make_signals(n_src, n_chan, n_smp, seed=70 + i, **more) for i in range(n_items)]
    return np.stack([p[0] for p in pairs]), np.stack([p[1] for p in pairs])
