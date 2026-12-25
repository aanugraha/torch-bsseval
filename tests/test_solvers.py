"""Tests of the solvers of the normal equations, also with linearly dependent references."""

import threading
import warnings

import cases
import numpy as np
import pytest
import torch
from helpers import assert_close, signals

import torch_bsseval as bsseval
from torch_bsseval import cholesky, evaluation, levinson
from torch_bsseval import solver as solvers

TOL = cases.TIGHT_TOL_DB


# --- options --------------------------------------------------------------
@pytest.mark.parametrize(
    "name",
    [
        "images/2src_2ch",
        "images/3src_2ch",
        "edge/short_mixing_filters",
        "frames_v3/window_2000_hop_1000",
        "frames_v4/512_taps",
        "edge/amplitude_1e-9",
    ],
)
def test_solvers_agree(name, options):
    case = cases.BY_NAME[name]
    ref, est = cases.signals(case)
    opt = {k: v for k, v in options.items() if k != "solver"}
    want = bsseval.bss_eval(ref, est, diagonal_loading=0.0, solver="cholesky", **case["call"], **opt)
    tol = TOL if case["level"] == "tight" else 0.05
    for solver in ("auto", "levinson"):
        assert_close(
            want, bsseval.bss_eval(ref, est, diagonal_loading=0.0, solver=solver, **case["call"], **opt), tol
        )


def test_fast_solvers(options):
    """All functions and settings give the result of the Cholesky solver."""
    opt = {k: v for k, v in options.items() if k != "solver"}
    ref, est = signals(n_src=3)
    for L, kw in (
        (1, {}),
        (2, {}),
        (6, {}),
        (129, {}),
        (64, dict(bsseval_sources_version=True)),
        (32, dict(window=1200, hop=700.5)),
        (32, dict(window=1200, hop=700.5, framewise_filters=False)),
    ):
        call = dict(
            dict(window=np.inf, hop=np.inf, compute_permutation=True, filters_len=L, framewise_filters=True),
            **kw,
        )
        want = bsseval.bss_eval(ref, est, solver="cholesky", **call, **opt)
        assert_close(want, bsseval.bss_eval(ref, est, solver="levinson", **call, **opt), 1e-10)
    # one source: the two projections are identical, so that the SIR is exactly infinite
    assert (
        bsseval.bss_eval_images(ref[:1], est[:1], filter_length=64, solver="levinson", **opt)[2][0] == np.inf
    )
    # signals too small for float32
    assert_close(
        bsseval.bss_eval_images(ref, est, filter_length=32, solver="cholesky", **opt),
        bsseval.bss_eval_images(1e-30 * ref, 1e-30 * est, filter_length=32, solver="levinson", **opt),
        1e-9,
    )


def test_substitution_in_blocks(options):
    """Compare the blocked substitution, used on a GPU for large matrices, with PyTorch."""
    torch.manual_seed(0)
    A = torch.randn(2, 200, 300, dtype=torch.float64, device=options["device"])
    factor = torch.linalg.cholesky(A @ A.mT)
    z = torch.randn(2, 200, 5, dtype=torch.float64, device=options["device"])
    want = torch.cholesky_solve(z, factor)
    for block in (1, 50, 64, 199):  # 50: the last block is full; 64: it is shorter
        assert float((cholesky._substitution(factor, block)(z.clone()) - want).abs().max()) <= 1e-9 * float(
            want.abs().max()
        )


def test_inverse_of_triangular_blocks(options):
    """Compare the inverse by matrix products, used on a GPU, with a triangular solve."""
    torch.manual_seed(0)
    for dtype, tol in ((torch.float64, 1e-12), (torch.float32, 1e-4)):
        for size in (1, 2, 16, 128):
            T = torch.tril(torch.randn(2, 3, size, size, dtype=dtype, device=options["device"])) / size**0.5
            T = T + 2 * torch.eye(size, dtype=dtype, device=options["device"])
            eye = torch.eye(size, dtype=dtype, device=options["device"]).expand_as(T)
            want = torch.linalg.solve_triangular(T, eye, upper=False)
            got = cholesky._lower_inverse(T)
            assert float((got - want).abs().max()) < tol
            assert float(torch.triu(got, 1).abs().max()) == 0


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


# --- references that are linearly dependent, or nearly so ------------------
@pytest.mark.parametrize("solver", ["cholesky", "levinson"])
def test_zero_reference_channel(solver, options):
    """A zero channel does not change the projection on the other channels."""
    ref, est = signals(zero_channel=(1, 0), shuffle=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = bsseval.score(
            ref, est, filter_length=16, find_permutation=False, **dict(options, solver=solver)
        )
    assert_close(out[:4], cases.direct(ref, est, 16), 1e-9)


@pytest.mark.parametrize("solver", ["cholesky", "levinson"])
def test_dependent_reference_channels(solver, options):
    """Copies and filtered copies give accurate scores, but signals with an empty band lose accuracy.

    A warning is given if the refinement alone does not reach the accuracy of float64.
    """
    opt = dict(options, solver=solver)
    ref, est = signals(shuffle=False)
    ref = ref / np.abs(ref).max()
    est = est / np.abs(est).max()
    copy = ref.copy()
    copy[1, :, 1] = copy[1, :, 0]
    filtered = ref.copy()
    filtered[0, :, 1] = np.convolve(filtered[0, :, 0], [0.5, -0.3, 0.2])[: ref.shape[1]]
    spectrum = np.fft.rfft(ref, axis=1)
    spectrum[:, spectrum.shape[1] // 2 :] = 0  # as after upsampling by two
    band = np.fft.irfft(spectrum, n=ref.shape[1], axis=1)
    for r, tol in ((copy, 1e-9), (filtered, 1e-9), (band, 0.05)):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out = bsseval.score(r, est, filter_length=32, find_permutation=False, **opt)
        assert r is filtered or any("linearly dependent" in str(w.message) for w in caught)
        want = cases.direct(r, est, 32)
        assert_close([out.sdr], [want[0]], 1e-9)
        assert_close(out[:4], want, tol)


def test_all_shifts_fail_for_one_matrix(options, monkeypatch):
    """If all attempted shifts fail for one matrix, only the solution of this system is NaN."""
    c = torch.tensor([[[1.0, 1.0], [1.0, 1.0]], [[1.0, 2.0], [2.0, 1.0]]], dtype=torch.float64)[..., None]
    c, d = c.to(options["device"]), torch.ones(2, 1, 2, 1, dtype=torch.float64, device=options["device"])
    for size in (solvers.MAX_FACTOR_BYTES, 1):
        monkeypatch.setattr(solvers, "MAX_FACTOR_BYTES", size)
        with pytest.warns(UserWarning, match="linearly dependent"):
            x = solvers.solve([(c, d)], "cholesky")[0]
        assert float((x[0].sum() - 1).abs()) <= 1e-9  # both equations: x0 + x1 = 1
        assert bool(x[1].isnan().all())


def test_only_the_difficult_frames_change_solver(options, monkeypatch):
    ref, est = signals(n_smp=4000, shuffle=False)
    alone = [
        bsseval.score(ref[:, t : t + 1000], est[:, t : t + 1000], filter_length=16, **options)
        for t in (0, 1000, 3000)
    ]
    ref[1, 2000:3000, 1] = ref[1, 2000:3000, 0]
    shapes = []
    plain = solvers._shifted_solve
    monkeypatch.setattr(solvers, "_shifted_solve", lambda c, d: (shapes.append(len(c)), plain(c, d))[1])
    with pytest.warns(UserWarning):
        out = bsseval.score(ref, est, frame_length=1000, filter_length=16, **dict(options, solver="levinson"))
    assert shapes and max(shapes) == 1
    for t, want in zip((0, 1, 3), alone):
        assert_close([x[:, t] for x in out[:4]], want[:4], 1e-9)
    assert_close([x[:, 2] for x in out[:4]], cases.direct(ref[:, 2000:3000], est[:, 2000:3000], 16), 1e-3)


def test_gradient_that_is_harder_than_the_evaluation(options):
    """The convergence of the backward pass is checked separately: only its right-hand side is difficult."""
    rho = 1 - 3e-8
    c = torch.tensor([[[1, rho], [rho, 1]], [[1, 0], [0, 1]]], dtype=torch.float64, device=options["device"])[
        ..., None
    ]
    grad = (
        torch.tensor([1.0, -1.0], dtype=torch.float64, device=options["device"])
        .reshape(1, 1, 2, 1)
        .repeat(2, 1, 1, 1)
    )
    for solver in ("levinson", "cholesky"):
        d = torch.zeros_like(grad).requires_grad_(True)
        solvers.solve([(c, d)], solver)[0].backward(grad)
        want = torch.stack([grad[0] / (1 - rho), grad[1]])
        assert float(((d.grad - want).abs() / want.abs()).max()) <= 1e-7


@pytest.mark.parametrize("filter_length", [64, 45, 2, 1])
def test_steps_of_the_levinson_recursion(filter_length, options, monkeypatch):
    """The recursion with FFTs gives the result of the recursion without FFTs, on the CPU and the device."""
    ref, est = signals(n_smp=4000, shuffle=False)
    options = dict(options, solver="levinson", filter_length=filter_length)
    monkeypatch.setattr(levinson, "SINGLE_STEPS", 1024)
    want = bsseval.score(ref, est, **options)
    for steps in (1, 3, 16):
        for batch in (0, 8):
            monkeypatch.setattr(levinson, "SINGLE_STEPS", steps)
            monkeypatch.setattr(levinson, "CPU_BATCH", batch)
            assert_close(bsseval.score(ref, est, **options)[:4], want[:4], 1e-10)


def test_number_of_cpu_threads_is_restored():
    """The number is restored after simultaneous use in several Python threads and after an error."""
    before = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        inside, leave = threading.Event(), threading.Event()

        def other():
            with levinson._ONE_CPU_THREAD:
                inside.set()
                leave.wait(10)

        thread = threading.Thread(target=other)
        with pytest.raises(RuntimeError):
            with levinson._ONE_CPU_THREAD:
                assert torch.get_num_threads() == 1
                thread.start()
                assert inside.wait(10)
                raise RuntimeError
        leave.set()
        thread.join()
        seen = []
        thread = threading.Thread(target=lambda: seen.append(torch.get_num_threads()))
        thread.start()
        thread.join()
        assert seen == [2] and torch.get_num_threads() == 2
    finally:
        torch.set_num_threads(before)


@pytest.mark.parametrize("chosen", [None, 3])
def test_number_of_cpu_threads_after_a_failed_restoration(chosen, monkeypatch):
    """The next use restores the number that the caller set last."""
    set_threads, before = torch.set_num_threads, torch.get_num_threads()
    context = levinson._OneCPUThread()

    def fails(n):
        if n != 1:
            raise RuntimeError("no restoration")
        set_threads(n)

    try:
        set_threads(2)
        with monkeypatch.context() as patch:
            patch.setattr(torch, "set_num_threads", fails)
            with pytest.raises(RuntimeError, match="no restoration"):
                with context:
                    pass
        assert torch.get_num_threads() == 1
        if chosen:
            set_threads(chosen)
        for _ in range(2):
            with context:
                assert torch.get_num_threads() == 1
            assert torch.get_num_threads() == (chosen or 2)
    finally:
        set_threads(before)


def test_cholesky_factors_one_after_the_other(options, monkeypatch):
    """Smaller batches of factors give the same scores and gradients."""
    ref, est = signals(n_smp=4000, shuffle=False)
    results = []
    for size in (solvers.MAX_FACTOR_BYTES, 1):
        monkeypatch.setattr(solvers, "MAX_FACTOR_BYTES", size)
        x = torch.tensor(est, device=options["device"], requires_grad=True)
        out = bsseval.score(
            ref,
            x,
            filter_length=16,
            frame_length=1000,
            differentiable=True,
            **dict(options, solver="cholesky"),
        )
        out.sar.sum().backward()
        results.append([out.sdr.detach().cpu().numpy(), out.sar.detach().cpu().numpy(), x.grad.cpu().numpy()])
    assert_close(results[1], results[0], 1e-10)


def test_equal_reference_channels_reach_the_last_solver(options):
    """Exact zeros in the recursion must cause the warning, not an error."""
    rng = np.random.default_rng(0)
    ref = np.repeat(rng.integers(-3, 4, size=(1, 256, 1)).astype(float), 2, axis=2)
    ref[:, :16] = ref[:, -16:] = 0
    options = dict(options, filter_length=4, find_permutation=False)
    est = rng.normal(size=ref.shape)
    with pytest.warns(UserWarning, match="linearly dependent"):
        want = bsseval.score(ref, est, **dict(options, solver="cholesky"))
    with pytest.warns(UserWarning, match="linearly dependent"):
        got = bsseval.score(ref, est, **dict(options, solver="levinson"))
    assert_close(got[:4], want[:4], 1e-8)


def test_dependent_channels_of_another_source(options, recwarn):
    """The projections on one source do not depend on the other sources, even if these are dependent."""
    ref, est = signals(shuffle=False)
    changed = ref.copy()
    changed[0, :, 1] = changed[0, :, 0]
    options = dict(options, solver="levinson", filter_length=17, find_permutation=False)
    want, got = ([bsseval.score(x, est, **options).isr[1:]] for x in (ref, changed))
    assert_close(got, want, 1e-12)


def test_equal_reference_channels_with_one_tap(options):
    """The refinement steps are zero at a wrong solution, and only the residual shows this error."""
    rng = np.random.default_rng(0)
    ref = rng.integers(-3, 4, size=(3, 2, 256, 2)).astype(float)
    ref[1, :, :, 1] = ref[1, :, :, 0]
    ref[:, :, :16] = ref[:, :, -16:] = 0
    ref, est = torch.tensor(ref), torch.tensor(rng.normal(size=ref.shape))
    results = []
    for name in ("cholesky", "levinson"):
        x, y = est.clone().requires_grad_(), ref.clone().requires_grad_()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            losses = [
                bsseval.bss_eval_loss(x, y, metric, filter_length=1, solver=name, reduction="none")
                for metric in ("sir", "sar")
            ]
        sum(loss.sum() for loss in losses).backward()
        results.append([v.detach().numpy() for v in losses] + [x.grad.numpy()])
        assert torch.isfinite(y.grad).all()
    assert_close(results[1], results[0], 1e-8)


def test_estimates_of_very_different_level(options):
    """The correlations of the quiet estimate are too small for float32, so the solver must scale them."""
    ref, est = signals(shuffle=False)
    ref, est = 1e-10 * ref, 1e-10 * est
    want = bsseval.score(ref, est, filter_length=16, find_permutation=False, **options)
    got = bsseval.score(
        ref, dict(quiet=1e-27 * est, normal=est), filter_length=16, find_permutation=False, **options
    )
    assert_close([got["quiet"].sir, got["quiet"].sar], [want.sir, want.sar], 1e-9)
    # reference channels with very different levels
    ref[0, :, 1] *= 1e-12
    out = bsseval.score(ref, est, filter_length=16, find_permutation=False, **options)
    assert_close(out[:4], cases.direct(ref, est, 16), 1e-9)


def test_no_warning_on_ordinary_signals(options):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for more in (dict(n_src=3), dict(n_chan=1), dict(est="perfect"), dict(est="noise")):
            bsseval.score(*signals(**more), filter_length=64, **options)


def test_gpu_equals_cpu(options):
    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    ref, est = signals(n_src=3)
    opt = {k: v for k, v in options.items() if k != "device"}
    for kw in (
        dict(window=np.inf, hop=np.inf, framewise_filters=True),
        dict(window=1000, hop=700, framewise_filters=False, filters_len=64),
    ):
        assert_close(
            bsseval.bss_eval(ref, est, device="cpu", **kw, **opt),
            bsseval.bss_eval(ref, est, device="cuda", **kw, **opt),
        )
