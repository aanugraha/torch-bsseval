"""Compare the package with the stored results of the MATLAB code, mir_eval and museval.

These tests need only torch, numpy and pytest.  The stored results are in
``reference.json``, which ``references.py`` writes.
"""

import functools

import cases
import numpy as np
import pytest
import references

import torch_bsseval as bsseval

STORED = references.load()["cases"]
NAMES = references.NAMES
PAIRS = [(c["name"], impl) for c in cases.CASES for impl in references.applicable(c)]


def _marks(name):
    return [pytest.mark.large] if cases.BY_NAME[name]["large"] else []


@functools.lru_cache(maxsize=4)
def _signals(name):
    return cases.signals(cases.BY_NAME[name])


def ours(name, impl, options):
    """Result of this package with the rules of the implementation ``impl``, in the stored format."""
    call, (ref, est) = cases.BY_NAME[name]["call"], _signals(name)
    try:
        if impl == "museval":
            out = bsseval.bss_eval(ref, est, **call, **options)
        else:
            whole = np.isinf(call["window"])
            out = bsseval.score(
                ref,
                est,
                criteria="sources" if call["bsseval_sources_version"] else "images",
                frame_length=None if whole else call["window"],
                hop_length=None if whole else call["hop"],
                find_permutation=call["compute_permutation"],
                filter_length=call["filters_len"],
                same_as=impl,
                **options,
            )
    except ValueError:
        return {"error": "ValueError"}
    result = {n: np.asarray(v, dtype=float).reshape(len(ref), -1) for n, v in zip((*NAMES, "perm"), out)}
    silent = cases.silent_frames(ref, est, call["window"], call["hop"])
    if impl == "matlab" and len(silent) > 1:  # references.py does not call the MATLAB code for silent frames
        for x in result.values():
            x[:, silent] = np.nan
    result["perm"] = np.where(np.isnan(result["perm"]), -1, result["perm"]).astype(int)
    return result


def check_value(mine, theirs, tol):
    """Compare two scores.  NaN and -inf must be equal.  For a perfect estimate, both must be very high."""
    if np.isnan(theirs) or theirs == -np.inf:
        return mine == theirs or (np.isnan(mine) and np.isnan(theirs))
    if theirs == np.inf:
        return mine > 290  # a few rounding errors of 1e-16 in the amplitude
    if theirs > cases.PERFECT_DB:
        return mine > cases.PERFECT_DB
    return abs(mine - theirs) <= tol


def check(mine, theirs, tol):
    """Assert that ``mine`` is equal to ``theirs`` within the tolerances ``tol`` in dB."""
    assert mine.get("error") == theirs.get("error")
    if "error" in mine:
        return
    for n in NAMES:
        x, y = np.asarray(mine[n], dtype=float), np.asarray(theirs[n], dtype=float)
        assert x.shape == y.shape, f"{n}: shape {x.shape} against {y.shape}"
        for a, b in zip(x.ravel(), y.ravel()):
            assert check_value(a, b, tol[n]), f"{n}: {a:.15g} dB against {b:.15g} dB (allowed {tol[n]:.1e})"
    assert np.asarray(mine["perm"]).tolist() == np.asarray(theirs["perm"]).tolist()


def check_ill_posed(mine, name):
    """Compare with a dense least-squares solution for the selected permutation (ill-posed cases)."""
    call, (ref, est) = cases.BY_NAME[name]["call"], _signals(name)
    for t, (a, b) in enumerate(cases.frames(call["window"], call["hop"], ref.shape[1])):
        want = cases.direct(
            ref[:, a:b], est[mine["perm"][:, t], a:b], call["filters_len"], call["bsseval_sources_version"]
        )
        got = np.array([mine[n][:, t] for n in NAMES])
        assert all(check_value(x, y, cases.TIGHT_TOL_DB) for x, y in zip(got.ravel(), want.ravel())), (
            got,
            want,
        )


@pytest.mark.parametrize(
    "mine,theirs,equal",
    [
        (10.0, 10.0 + 1e-9, True),
        (10.0, 10.1, False),
        (np.nan, np.nan, True),
        (np.nan, 10.0, False),
        (10.0, np.nan, False),
        (np.inf, np.inf, True),
        (-np.inf, -np.inf, True),
        (np.inf, -np.inf, False),
        (200.0, np.inf, False),
        (310.0, np.inf, True),
        (200.0, 121.0, False),
        (250.0, 290.0, True),
        (100.0, 290.0, False),
        (np.inf, 100.0, False),
    ],
)
def test_the_comparison_itself(mine, theirs, equal):
    assert check_value(mine, theirs, cases.TIGHT_TOL_DB) == equal


@pytest.mark.parametrize("name", [pytest.param(c["name"], marks=_marks(c["name"])) for c in cases.CASES])
def test_signals_are_the_stored_ones(name):
    assert name in STORED, "no stored reference: run tests/references.py"
    assert cases.sha256(*_signals(name)) == STORED[name]["sha256"]
    assert sorted(STORED[name]["results"]) == sorted(references.applicable(cases.BY_NAME[name]))


@pytest.mark.parametrize(
    "name", [pytest.param(c["name"], marks=_marks(c["name"])) for c in cases.CASES if c["level"] == "tight"]
)
def test_references_agree_with_each_other(name):
    """In the "tight" cases, the stored results of the implementations agree within rounding errors."""
    results = STORED[name]["results"]
    skip = ("museval",) if cases.BY_NAME[name]["loading_matters"] else ()
    ok = [r for impl, r in results.items() if "error" not in r and impl not in skip]
    for a in ok:
        for b in ok:
            assert references.max_diff(a, b) <= cases.TIGHT_TOL_DB


@pytest.mark.parametrize("name,impl", [pytest.param(n, i, marks=_marks(n), id=f"{n}[{i}]") for n, i in PAIRS])
def test_against_stored_reference(name, impl, options):
    case, stored = cases.BY_NAME[name], STORED[name]["results"][impl]
    if stored.get("error", "ValueError") != "ValueError":
        pytest.skip(f"{impl} stops with {stored['error']} on this singular matrix")
    mine = ours(name, impl, options)
    if case["level"] == "ill-posed":
        check_ill_posed(mine, name)
    else:
        check(mine, stored, case["tol"] or dict.fromkeys(NAMES, cases.TIGHT_TOL_DB))
