"""Tests of the metrics, the inputs, the frames, the permutation search and the special cases."""

import os
import runpy
import sys

import cases
import numpy as np
import pytest
import torch
from helpers import assert_close, signals, three_estimates

import torch_bsseval as bsseval
from torch_bsseval import decomposition, evaluation

TOL = cases.TIGHT_TOL_DB


# --- definition -------------------------------------------------------------
def test_definition(options):
    """Compare with a direct least-squares solution, for signal lengths near multiples of the FFT hop."""
    for L in (1, 2, 9):
        hop = decomposition.block_length(L) - 2 * (L - 1)
        for n_smp in (12 * L + 1, hop - 1, hop, hop + 1, 2 * hop + 1, decomposition.block_length(L) - L + 1):
            ref, est = signals(n_smp=n_smp, seed=n_smp, shuffle=False)
            for sources in (False, True):
                got = bsseval.score(
                    ref,
                    est,
                    criteria="sources" if sources else "images",
                    filter_length=L,
                    find_permutation=False,
                    **options,
                )
                assert_close(got[:4], cases.direct(ref, est, L, sources), 1e-9)


# --- inputs ---------------------------------------------------------------
def test_wrappers_are_the_general_function(options):
    ref, est = signals()
    whole = dict(
        window=np.inf,
        hop=np.inf,
        framewise_filters=True,
        compute_permutation=True,
        diagonal_loading=0.0,
        **options,
    )
    full = bsseval.bss_eval(ref, est, **whole)
    short = bsseval.bss_eval_images(ref, est, **options)
    assert all(x.shape == (2,) for x in short)
    assert_close([x[:, 0] for x in full], short, 0)
    sdr, isr, sir, sar, perm = bsseval.bss_eval(ref, est, bsseval_sources_version=True, **whole)
    assert np.isnan(isr).all()
    assert_close([x[:, 0] for x in (sdr, sir, sar, perm)], bsseval.bss_eval_sources(ref, est, **options), 0)
    frames = dict(window=1000, hop=800)
    full = bsseval.bss_eval(
        ref, est, filters_len=32, framewise_filters=True, diagonal_loading=0.0, **frames, **options
    )
    assert_close(full, bsseval.bss_eval_images_framewise(ref, est, filter_length=32, **frames, **options), 0)
    sdr, isr, sir, sar, perm = bsseval.bss_eval(
        ref,
        est,
        framewise_filters=True,
        bsseval_sources_version=True,
        filters_len=32,
        diagonal_loading=0.0,
        **frames,
        **options,
    )
    assert_close(
        (sdr, sir, sar, perm),
        bsseval.bss_eval_sources_framewise(ref, est, filter_length=32, **frames, **options),
        0,
    )


def test_mono_shapes(options):
    ref, est = signals(n_chan=1)
    a = bsseval.bss_eval_images(ref, est, filter_length=64, **options)
    b = bsseval.bss_eval_images(ref[:, :, 0], est[:, :, 0], filter_length=64, **options)
    assert_close(a, b, 0)
    c = bsseval.bss_eval_images(ref[0, :, 0], est[1, :, 0], filter_length=64, **options)
    assert c[0].shape == (1,)


def test_input_types(options):
    ref, est = cases.make_signals(2, 2, 3000, scale=-17)
    ref, est = np.round(ref), np.round(est)  # integers that fit in int16
    assert np.abs(ref).max() < 2**15 and np.abs(est).max() < 2**15
    want = bsseval.bss_eval_images(ref, est, filter_length=64, **options)
    for convert in (
        lambda x: x.astype(np.int16),
        lambda x: x.astype(np.float32),
        lambda x: x.tolist(),
        lambda x: torch.from_numpy(x),
        lambda x: torch.from_numpy(x).to(options["device"]),
        lambda x: np.asfortranarray(x),
    ):
        assert_close(
            want, bsseval.bss_eval_images(convert(ref), convert(est), filter_length=64, **options), 1e-12
        )


def test_evaluate_like_museval(options):
    ref, est = signals(n_smp=5000)
    kw = dict(win=1200, hop=900)
    want = bsseval.bss_eval(
        ref,
        est,
        window=1200,
        hop=900,
        compute_permutation=False,
        filters_len=512,
        framewise_filters=False,
        **options,
    )
    assert_close(want[:4], bsseval.evaluate(ref, est, **kw, **options), 0)
    v3 = bsseval.bss_eval(
        ref,
        est,
        window=1200,
        hop=900,
        compute_permutation=False,
        filters_len=512,
        framewise_filters=True,
        **options,
    )
    assert_close(v3[:4], bsseval.evaluate(ref, est, mode="v3", **kw, **options), 0)
    # longer estimates are truncated, and shorter estimates are zero-padded
    longer = np.concatenate([est, est[:, :700]], axis=1)
    assert_close(want[:4], bsseval.evaluate(ref, longer, **kw, **options), 0)
    shorter = est[:, :4300]
    padded = np.concatenate([shorter, np.zeros((2, 700, 2))], axis=1)
    assert_close(
        bsseval.evaluate(ref, padded, **kw, **options), bsseval.evaluate(ref, shorter, **kw, **options), 0
    )
    with pytest.raises(ValueError):
        bsseval.evaluate(ref, shorter, padding=False, **kw, **options)
    mono = bsseval.evaluate(ref[:1, :, :1], est[:1, :, :1], **kw, **options)
    assert_close(mono, bsseval.evaluate(ref[0, :, 0], est[0, :, 0], **kw, **options), 0)


def test_errors(options):
    ref, est = signals(n_smp=1000)
    with pytest.raises(ValueError):
        bsseval.bss_eval_images(ref, est[:, :900], **options)
    with pytest.raises(ValueError):
        bsseval.bss_eval_images(ref[None], est[None], **options)
    with pytest.raises(ValueError):
        bsseval.score(1.0, 1.0, **options)
    with pytest.raises(ValueError):
        bsseval.bss_eval_images(ref, est, solver="qr", **{k: v for k, v in options.items() if k != "solver"})
    with pytest.raises(ValueError):
        bsseval.bss_eval_images(ref, est, filter_length=0, **options)
    with pytest.raises(ValueError):
        bsseval.bss_eval(ref, est, window=100, hop=np.inf, **options)
    with pytest.raises(ValueError):
        bsseval.bss_eval(ref, est, window=100, hop=0, **options)
    with pytest.raises(ValueError):
        bsseval.bss_eval(ref, est, window=0.5, hop=10, **options)
    silent = ref.copy()
    silent[1] = 0
    with pytest.raises(ValueError):
        bsseval.bss_eval_images(silent, est, **options)
    with pytest.raises(ValueError):
        bsseval.bss_eval_images(ref, silent, **options)


def test_empty_input(options):
    empty = np.zeros((0, 0, 0))
    for function, n_results in (
        (bsseval.bss_eval_images, 5),
        (bsseval.bss_eval_images_framewise, 5),
        (bsseval.bss_eval_sources, 4),
        (bsseval.bss_eval_sources_framewise, 4),
    ):
        out = function(empty, empty, **options)
        assert len(out) == n_results and all(x.size == 0 for x in out)
    x = torch.zeros((0, 0, 0), requires_grad=True)
    sdr = bsseval.score(empty, {"a": x}, differentiable=True, **options)["a"].sdr
    assert sdr.shape == (0,) and sdr.requires_grad


# --- invariances ----------------------------------------------------------
def test_one_source_has_infinite_sir(options):
    for n_chan in (1, 2):
        ref, est = signals(n_src=1, n_chan=n_chan)
        for L in (16, 512):
            sdr, isr, sir, sar, perm = bsseval.bss_eval_images(ref, est, filter_length=L, **options)
            assert sir[0] == np.inf and np.isfinite([sdr[0], isr[0], sar[0]]).all()


def test_scale_invariance(options):
    """Without the diagonal loading of museval, the metrics do not depend on the level of the signals."""
    ref, est = signals()
    want = bsseval.bss_eval_images(ref, est, filter_length=64, **options)
    for k in (-40, -10, 10, 40):
        assert_close(
            want, bsseval.bss_eval_images(ref * 2.0**k, est * 2.0**k, filter_length=64, **options), 1e-9
        )


def test_order_of_the_estimates(options):
    ref, est = signals(n_src=3, shuffle=False)
    base = bsseval.bss_eval_images(ref, est, filter_length=64, **options)
    assert base[4].tolist() == [0, 1, 2]
    order = [2, 0, 1]
    moved = bsseval.bss_eval_images(ref, est[order], filter_length=64, **options)
    assert moved[4].tolist() == [order.index(j) for j in range(3)]
    assert_close(base[:4], moved[:4], 1e-10)
    # without the search, the estimates are used in the given order
    fixed = bsseval.bss_eval_images(ref, est, compute_permutation=False, filter_length=64, **options)
    assert_close(base, fixed, 1e-10)


def test_order_of_the_channels(options):
    ref, est = signals(n_chan=3)
    a = bsseval.bss_eval_images(ref, est, filter_length=64, **options)
    b = bsseval.bss_eval_images(ref[:, :, ::-1].copy(), est[:, :, ::-1].copy(), filter_length=64, **options)
    assert_close(a, b, 1e-9)


def test_frames_are_independent_evaluations(options):
    """With filters for each frame, the scores of a frame are those of a call with this frame only."""
    ref, est = signals(n_smp=5000)
    w, h = 1500.5, 700.25
    sdr, isr, sir, sar, perm = bsseval.bss_eval(
        ref, est, w, h, True, 64, True, diagonal_loading=0.0, **options
    )
    fr = cases.frames(w, h, 5000)
    assert sdr.shape == (2, len(fr)) and perm.shape == (2, len(fr))
    for t, (a, b) in enumerate(fr):
        one = bsseval.bss_eval_images(ref[:, a:b], est[:, a:b], filter_length=64, **options)
        assert_close([sdr[:, t], isr[:, t], sir[:, t], sar[:, t], perm[:, t]], one, 1e-10)


def test_frame_rule_is_the_one_of_museval():
    for length in (1, 7, 100, 1001):
        for window in (1, 3, 99.5, 100, 101, 1000, 5000, np.inf):
            for hop in (1, 2.5, 50, 100, 333.3, 2000) if window < length else (np.inf,):
                assert evaluation._frames(window, hop, length) == cases.frames(window, hop, length)


def test_batches_of_frames_do_not_change_the_result(options, monkeypatch):
    ref, est = signals(n_smp=6000, silence=(("ref", 0, 2000, 3000),))
    for framewise in (True, False):
        kw = dict(window=1000, hop=500, filters_len=32, framewise_filters=framewise, compute_permutation=True)
        together = bsseval.bss_eval(ref, est, **kw, **options)
        monkeypatch.setattr(decomposition, "_items_per_batch", lambda *_: 1)
        one_by_one = bsseval.bss_eval(ref, est, **kw, **options)
        monkeypatch.undo()
        assert np.isnan(together[0]).any()
        assert_close(together, one_by_one, 1e-10)


def test_silent_frames_on_the_device(options):
    """The silence test gives the same result for one frame and for many frames."""
    ref, est = signals(n_src=2)
    ref[0, 1000:2500] = 0  # frames in this range are silent, but the whole signal is not
    x = torch.tensor(ref, device=options["device"])
    n = x.shape[1]
    assert evaluation._silent(x, [(0, n)]).tolist() == [False]
    assert evaluation._silent(torch.zeros_like(x), [(0, n)]).tolist() == [True]
    frames = [(0, 1000), (1000, 2500), (1200, 2000), (2499, 2501), (2500, n), (0, n)]
    want = [bool((x[:, a:b].sum(dim=2) == 0).all(dim=1).any()) for a, b in frames]
    assert want == [False, True, True, False, False, False]
    assert evaluation._silent(x, frames).tolist() == want


# --- rules of the three implementations for special cases -----------------
def test_rules_of_mir_eval(options):
    # fewer than two frames: the whole signal is evaluated
    ref, est = signals()
    whole = bsseval.bss_eval_images(ref, est, filter_length=32, **options)
    assert_close(
        whole,
        [
            x[:, 0]
            for x in bsseval.bss_eval_images_framewise(
                ref, est, 2000, 1500, True, filter_length=32, **options
            )
        ],
        1e-10,
    )
    assert bsseval.bss_eval_images_framewise(ref, est, 2000, 1000, filter_length=32, **options)[0].shape == (
        2,
        2,
    )
    # museval and the default settings evaluate the only full frame
    one = bsseval.score(
        ref, est, frame_length=2000, hop_length=1500, filter_length=32, find_permutation=True, **options
    )
    assert_close(
        bsseval.bss_eval_images(ref[:, :2000], est[:, :2000], filter_length=32, **options),
        [x[:, 0] for x in one],
        1e-10,
    )
    # a frame with a silent source: all results are NaN, also the permutation
    ref[0, 1000:2000] = 0
    for f in (bsseval.bss_eval_images_framewise, bsseval.bss_eval_sources_framewise):
        out = f(ref, est, 1000, 1000, filter_length=32, **options)
        rows = [out[0], out[2], out[3], out[-1]]
        assert all(np.isnan(x).tolist() == [[False, True, False]] * 2 for x in rows)
    with pytest.raises(ValueError, match="hop length"):
        bsseval.bss_eval_images_framewise(ref, est, 1000, 0, **options)


def test_search_with_a_silent_frame_as_in_museval(options):
    """With one set of filters, a silent source in one frame makes the mean SIR of all permutations NaN."""
    ref, est = signals()
    settings = dict(frame_length=1000, same_as="museval", find_permutation=True, filter_length=32, **options)
    assert bsseval.score(ref, est, **settings).permutation.tolist() == [1, 0]
    ref[0, 1000:2000] = 0
    assert bsseval.score(ref, est, **settings).permutation.tolist() == [0, 1]


def test_rules_of_matlab(options):
    # equally good permutations: MATLAB uses the first of perms(1:2) = [2 1; 1 2], mir_eval the given order
    ref, est = signals()
    same = np.stack([est[0], 2 * est[0]])
    assert bsseval.score(ref, same, filter_length=32, same_as="matlab", **options).permutation.tolist() == [
        1,
        0,
    ]
    assert bsseval.score(ref, same, filter_length=32, same_as="mir_eval", **options).permutation.tolist() == [
        0,
        1,
    ]
    # MATLAB ignores a mean SIR of NaN, also if all others are -inf.  BSS Eval 3.0 in Octave gives this result
    # with 512 taps.  Here, one tap avoids the rounding errors that make infinite scores finite.
    ref = np.zeros((3, 3073, 1))
    ref[[0, 1, 2], [0, 1024, 2048]] = 1
    est = ref[[2, 1, 1]] + ref[[2, 2, 2]] * [[[0]], [[1]], [[1]]]
    out = bsseval.score(ref, est, filter_length=1, same_as="matlab", **options)
    assert out.permutation.tolist() == [2, 0, 1] and out.sir.tolist() == [-np.inf, -np.inf, 0]
    # 0 / 0 is NaN
    ref, est = signals()
    est[0] = 0  # a silent estimated source is not an error in MATLAB
    out = bsseval.score(ref, est, filter_length=8, find_permutation=False, same_as="matlab", **options)
    assert abs(out.sdr[0]) < TOL and abs(out.isr[0]) < TOL and np.isnan(out.sir[0]) and np.isnan(out.sar[0])
    assert np.isfinite(np.stack(out[:4])[:, 1]).all()


# --- score: one set of names for all settings -----------------------------
def test_score_gives_the_numbers_of_the_named_functions(options):
    ref, est = signals(n_src=3, n_smp=4000)

    def with_isr(out):  # as in mir_eval, the functions for sources return no ISR
        assert len(out) == 4
        return (out[0], np.full_like(out[0], np.nan), *out[1:])

    pairs = [
        (bsseval.score(ref, est, **options), bsseval.bss_eval_images(ref, est, **options)),
        (
            bsseval.score(ref, est, same_as="mir_eval", **options),
            bsseval.bss_eval_images(ref, est, **options),
        ),
        (
            bsseval.score(ref, est, criteria="sources", **options),
            with_isr(bsseval.bss_eval_sources(ref, est, **options)),
        ),
        (
            bsseval.score(ref, est, find_permutation=False, filter_length=32, **options),
            bsseval.bss_eval_images(ref, est, False, filter_length=32, **options),
        ),
        (
            bsseval.score(
                ref,
                est,
                frame_length=1200,
                hop_length=700.5,
                find_permutation=True,
                filter_length=32,
                **options,
            ),
            bsseval.bss_eval_images_framewise(ref, est, 1200, 700.5, True, filter_length=32, **options),
        ),
        (
            bsseval.score(ref, est, criteria="sources", frame_length=1000, filter_length=32, **options),
            with_isr(bsseval.bss_eval_sources_framewise(ref, est, 1000, 1000, filter_length=32, **options)),
        ),
        # as in mir_eval, frames are evaluated without a permutation search by default
        (
            bsseval.score(ref, est, frame_length=1000, filter_length=32, same_as="mir_eval", **options),
            bsseval.bss_eval_images_framewise(ref, est, 1000, 1000, filter_length=32, **options),
        ),
        (
            bsseval.score(
                ref, est, frame_length=1000, hop_length=500, filter_length=32, same_as="museval", **options
            ),
            bsseval.bss_eval(ref, est, 1000, 500, False, 32, False, False, **options),
        ),
        (
            bsseval.score(
                ref,
                est,
                frame_length=1000,
                filters="whole_signal",
                find_permutation=True,
                filter_length=32,
                diagonal_loading=bsseval.MUSEVAL_DIAGONAL_LOADING,
                **options,
            ),
            bsseval.bss_eval(ref, est, 1000, 1000, True, 32, False, False, **options),
        ),
        (
            bsseval.score(ref, est, same_as="museval", filter_length=32, **options),
            bsseval.bss_eval(ref, est, np.inf, np.inf, False, 32, False, False, **options),
        ),
    ]
    for got, want in pairs:
        assert isinstance(got, bsseval.Result) and got._fields == ("sdr", "isr", "sir", "sar", "permutation")
        for x, y in zip(got, want):
            x, y = np.asarray(x), np.asarray(y)
            y = y[:, 0] if y.ndim == 2 and x.ndim == 1 else y
            assert x.shape == y.shape and np.array_equal(x, y, equal_nan=True)
    # shapes: without frames, there is no frame axis; the permutation has one only if it can change
    whole = bsseval.score(ref, est, filter_length=16, **options)
    assert whole.sdr.shape == (3,) and whole.permutation.shape == (3,)
    frames = bsseval.score(ref, est, frame_length=1000, filter_length=16, **options)
    assert frames.sdr.shape == (3, 4) and frames.permutation.shape == (3, 4)
    once = bsseval.score(ref, est, frame_length=1000, filters="whole_signal", filter_length=16, **options)
    assert once.sdr.shape == (3, 4) and once.permutation.shape == (3,)
    sdr, isr, sir, sar, permutation = whole
    assert sdr is whole.sdr and permutation is whole.permutation
    # the museval interface gives the same scores as same_as="museval"
    mus = bsseval.evaluate(ref, est, win=1000, hop=1000, **options)
    same = bsseval.score(ref, est, frame_length=1000, hop_length=1000, same_as="museval", **options)
    assert all(np.array_equal(a, b, equal_nan=True) for a, b in zip(mus, same[:4]))


def test_score_with_several_estimates_and_errors(options):
    ref, est = signals(n_src=2, n_smp=3000)
    ests = {"one": est, "two": 0.8 * est + 0.2 * ref}
    out = bsseval.score(ref, ests, filter_length=32, **options)
    assert list(out) == ["one", "two"] and all(isinstance(x, bsseval.Result) for x in out.values())
    for name, x in ests.items():
        alone = bsseval.score(ref, x, filter_length=32, **options)
        assert_close(alone, out[name], 1e-10)
    for bad in (dict(criteria="image"), dict(filters="frame"), dict(same_as="bsseval"), dict(hop_length=100)):
        with pytest.raises(ValueError):
            bsseval.score(ref, est, **bad, **options)
    with pytest.raises(TypeError):
        bsseval.score(ref, est, window=100, **options)
    with pytest.raises(TypeError):  # as in mir_eval, the whole-signal function has no frame arguments
        bsseval.bss_eval_images(ref, est, frame_length=100, **options)
    # gradients through score
    e = torch.tensor(est, requires_grad=True)
    r = bsseval.score(ref, e, filter_length=16, find_permutation=False, differentiable=True, **options)
    r.sir.sum().backward()
    assert torch.isfinite(e.grad).all() and e.grad.abs().sum() > 0


# --- several estimates of the same references -----------------------------
def test_several_estimates_in_one_call(options):
    """A dictionary of estimates gives the results of separate calls."""
    ref, est = signals(n_src=3, n_smp=4000)
    ests = three_estimates(ref, est)
    for kw in (
        dict(window=np.inf, hop=np.inf, compute_permutation=True, filters_len=64, framewise_filters=True),
        dict(
            window=np.inf,
            hop=np.inf,
            compute_permutation=False,
            filters_len=48,
            framewise_filters=True,
            bsseval_sources_version=True,
        ),
        dict(window=1200, hop=700.5, compute_permutation=True, filters_len=32, framewise_filters=True),
        dict(window=1200, hop=700.5, compute_permutation=True, filters_len=32, framewise_filters=False),
        dict(window=np.inf, hop=np.inf, compute_permutation=True, filters_len=1, framewise_filters=True),
    ):
        for solver in ("cholesky", "levinson"):
            opt = dict(options, solver=solver)
            together = bsseval.bss_eval(ref, ests, **kw, **opt)
            assert list(together) == list(ests)
            for name, x in ests.items():
                assert_close(bsseval.bss_eval(ref, x, **kw, **opt), together[name], 1e-10)
    # the functions of mir_eval, and one source
    for f in (bsseval.bss_eval_images, bsseval.bss_eval_sources):
        together = f(ref, ests, filter_length=32, **options)
        for name, x in ests.items():
            alone = f(ref, x, filter_length=32, **options)
            assert together[name][0].shape == (3,)
            assert_close(alone, together[name], 1e-10)
    together = bsseval.bss_eval_images_framewise(ref, ests, 1500, 1000, filter_length=16, **options)
    assert_close(
        bsseval.bss_eval_images_framewise(ref, ests[3], 1500, 1000, filter_length=16, **options),
        together[3],
        1e-10,
    )
    one = bsseval.bss_eval_images(ref[:1], {k: v[:1] for k, v in ests.items()}, filter_length=32, **options)
    assert all(x[2][0] == np.inf for x in one.values())
    # the museval interface, with estimates of different lengths
    cut = {"short": est[:, :3500], "long": np.concatenate([est, est[:, :100]], axis=1)}
    together = bsseval.evaluate(ref, cut, win=1000, hop=1000, **options)
    for name, x in cut.items():
        alone = bsseval.evaluate(ref, x, win=1000, hop=1000, **options)
        assert len(together[name]) == 4
        assert_close(alone, together[name], 1e-10)
    assert bsseval.bss_eval_images(ref, {}, **options) == {}


def test_several_estimates_with_silence_and_errors(options):
    ref, est = signals(n_src=2, n_smp=4000)
    ests = three_estimates(ref, est)
    ests["second"] = ests["second"].copy()
    ests["second"][1, 1000:2100] = 0  # silent in some frames in which the other estimates are not silent
    kw = dict(window=500, hop=500, compute_permutation=True, filters_len=16)
    for framewise in (True, False):
        together = bsseval.bss_eval(ref, ests, framewise_filters=framewise, **kw, **options)
        for name, x in ests.items():
            alone = bsseval.bss_eval(ref, x, framewise_filters=framewise, **kw, **options)
            assert_close(alone, together[name], 1e-10)
        assert np.isnan(together["second"][0]).any() and not np.isnan(together["first"][0]).any()
    silent = dict(ests, quiet=np.zeros_like(est))
    with pytest.raises(ValueError, match="quiet"):
        bsseval.bss_eval_images(ref, silent, **options)
    with pytest.raises(ValueError, match="same shape"):
        bsseval.bss_eval_images(ref, dict(ests, wrong=est[:, :100]), **options)


def test_several_estimates_with_gradients(options):
    ref, est = signals(n_src=2, n_smp=1500)
    ests = {k: torch.tensor(v, requires_grad=True) for k, v in three_estimates(ref, est).items()}
    out = bsseval.bss_eval(ref, ests, np.inf, np.inf, False, 24, True, differentiable=True, **options)
    sum(x[2].sum() + x[3].sum() for x in out.values()).backward()
    for x in ests.values():
        alone = torch.tensor(x.detach().cpu().numpy(), requires_grad=True)
        o = bsseval.bss_eval(ref, alone, np.inf, np.inf, False, 24, True, differentiable=True, **options)
        (o[2].sum() + o[3].sum()).backward()
        assert float((x.grad - alone.grad).abs().max()) <= 1e-8 * float(alone.grad.abs().max())


# --- special inputs -------------------------------------------------------
@pytest.mark.parametrize("value", [np.nan, np.inf])
@pytest.mark.parametrize("solver", ["levinson", "cholesky"])
def test_unusable_estimate_changes_no_other_result(solver, value, options, recwarn):
    ref, est = signals(shuffle=False)
    options = dict(options, solver=solver, find_permutation=False, filter_length=64)
    clean = bsseval.score(ref, est, **options)
    bad = est.copy()
    bad[0, 100, 0] = value
    results = bsseval.score(ref, {"bad": bad, "good": est}, **options)
    assert_close(results["good"][:4], clean[:4], 1e-10)
    for out in (results["bad"], bsseval.score(ref, bad, **options)):
        assert all(np.isnan(x[0]) for x in out[:4])
        assert_close([x[1:] for x in out[:4]], [x[1:] for x in clean[:4]], 1e-10)
    frames = dict(options, frame_length=1000)
    out = bsseval.score(ref, bad, filters="whole_signal", **frames)
    assert all(np.isnan(x[0]).all() and np.isfinite(x[1]).all() for x in out[:4])
    clean, broken = bsseval.score(ref, est, **frames), ref.copy()
    broken[0, 100, 0] = np.inf  # in the first frame
    out = bsseval.score(broken, est, **frames)
    assert not np.isfinite(out.sir[:, 0]).any()
    assert_close([x[:, 1:] for x in out[:4]], [x[:, 1:] for x in clean[:4]], 1e-10)
    assert not len(recwarn)


def test_numpy_views_with_negative_strides(options):
    ref, est = signals(shuffle=False)
    for view in (est[::-1], est[:, ::-1], est[:, :, ::-1]):
        assert_close(
            bsseval.score(ref, view, filter_length=16, **options),
            bsseval.score(ref, view.copy(), filter_length=16, **options),
            0,
        )
    assert float(bsseval.bss_eval_loss(est[None, ::-1], ref[None, ::-1])) == float(
        bsseval.bss_eval_loss(est[None], ref[None])
    )


def test_device_of_the_tensors_in_a_dictionary(monkeypatch):
    """Without ``device``, the tensors determine the device, also those in a dictionary."""
    ref, est = signals(shuffle=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    to_3d, devices = evaluation.as_3d, []
    monkeypatch.setattr(
        evaluation, "as_3d", lambda x, device: (devices.append(device.type), to_3d(x, device))[1]
    )
    bsseval.score(ref, {"one": torch.tensor(est)}, filter_length=16)
    bsseval.evaluate(ref, torch.tensor(est))
    bsseval.evaluate(ref, {"one": est, "two": torch.tensor(est)})
    assert set(devices) == {"cpu"}


def test_infinite_values_leave_the_other_gradients_finite(options):
    """The SIR of the first source is infinite; the gradient of the SAR is known in closed form."""
    device = options["device"]
    ref = torch.tensor([[1, 0, 0], [0, 1, 0]], dtype=torch.float64, device=device)[None, :, :, None]
    est = torch.tensor([[0, 1, 1], [1, 0, 1]], dtype=torch.float64, device=device)[
        None, :, :, None
    ].requires_grad_(True)
    bsseval.bss_eval_loss(est, ref, "sar", filter_length=1).backward()
    want = 10 / np.log(10) * np.array([[0, -1, 1], [-1, 0, 1]])
    assert np.abs(est.grad[0, :, :, 0].cpu().numpy() - want).max() <= 1e-9

    ref, est = signals(shuffle=False)
    est[:, 1000:2000] = 0  # a silent frame of one estimate, evaluated in one call with another estimate
    quiet = torch.tensor(est, device=device, requires_grad=True)
    out = bsseval.score(
        ref,
        {"other": ref[::-1] + est, "quiet": quiet},
        frame_length=1000,
        filter_length=16,
        differentiable=True,
        **options,
    )
    torch.nanmean(out["quiet"].sar).backward()
    assert torch.isfinite(quiet.grad).all() and quiet.grad.abs().sum() > 0

    ref, est = signals(shuffle=False)
    bad = est.copy()
    bad[0, 100, 0] = np.nan
    gradients = []
    for estimates in ({"good": est}, {"good": est, "bad": bad}):  # both use the same references
        shared = torch.tensor(ref, device=device, requires_grad=True)
        bsseval.score(shared, estimates, filter_length=16, differentiable=True, **options)[
            "good"
        ].sar.sum().backward()
        gradients.append(shared.grad.cpu().numpy())
    assert np.abs(gradients[1] - gradients[0]).max() <= 1e-9 * np.abs(gradients[0]).max()

    num, den = (
        torch.tensor(x, dtype=torch.float64, requires_grad=True)
        for x in ([1.0, np.inf, 0.0, 1e300], [1.0, 1.0, 1.0, 1e-300])
    )
    values = decomposition.db(num, den)
    assert values.tolist() == [0, np.inf, -np.inf, np.inf]
    values[0].backward()
    assert torch.isfinite(num.grad).all() and torch.isfinite(den.grad).all()


@pytest.mark.parametrize("mode", [[], ["--frame-length", "2000"], ["--estimates", "2"]])
def test_benchmark(mode, monkeypatch, capsys):
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "benchmark.py")
    monkeypatch.setattr(sys, "argv", [path, "2", "1", "0.5", "--device", "cpu", "--repeat", "1"] + mode)
    runpy.run_path(path, run_name="__main__")
    printed = capsys.readouterr().out
    assert all(name in printed for name in ("auto", "levinson", "cholesky"))
