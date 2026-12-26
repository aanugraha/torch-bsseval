"""Tests of the solvers of the normal equations, also with linearly dependent references."""

import threading
import warnings

import cases
import numpy as np
import pytest
import torch
from helpers import assert_close, signals

import torch_bsseval as bsseval
from torch_bsseval import cholesky, levinson
from torch_bsseval import solver as solvers

TOL = cases.TIGHT_TOL_DB


def solve(c, d, solver):
    """The solution of the normal equations for given correlations, without signals."""
    (solution,) = solvers.prepare([c], solver)
    return solution(d)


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
    # signals of a very low level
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
    for size in (1, 2, 16, 128):
        eye = torch.eye(size, dtype=torch.float64, device=options["device"])
        T = torch.randn(2, 3, size, size, dtype=torch.float64, device=options["device"]).tril()
        T = T / size**0.5 + 2 * eye
        want = torch.linalg.solve_triangular(T, eye.expand_as(T), upper=False)
        got = cholesky._lower_inverse(T)
        assert float((got - want).abs().max()) < 1e-12
        assert float(torch.triu(got, 1).abs().max()) == 0


# --- references that are linearly dependent, or nearly so ------------------
@pytest.mark.parametrize("solver", ["cholesky", "levinson"])
def test_zero_reference_channel(solver, options):
    """A zero channel does not change the projection on the other channels."""
    ref, est = signals(zero_channel=(1, 0), shuffle=False)
    with pytest.warns(UserWarning, match="nearly singular"):
        out = bsseval.score(
            ref, est, filter_length=16, find_permutation=False, **dict(options, solver=solver)
        )
    assert_close(out[:4], cases.direct(ref, est, 16), 1e-9)


@pytest.mark.parametrize("solver", ["cholesky", "levinson"])
def test_dependent_reference_channels(solver, options):
    """Copies and filtered copies give accurate scores, but signals with an empty band lose accuracy."""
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
        assert bool(caught) == (r is not filtered) and all(
            "nearly singular" in str(w.message) for w in caught
        )
        want = cases.direct(r, est, 32)
        assert_close([out.sdr], [want[0]], 1e-9)
        assert_close(out[:4], want, tol)


@pytest.mark.parametrize("solver", ["cholesky", "levinson"])
@pytest.mark.parametrize("n_chan, filter_length", [(8, 32), (16, 16)])
def test_microphone_arrays(n_chan, filter_length, solver, options):
    """Low frequencies at close microphones: the errors are small, but the system is nearly singular."""
    ref, est = cases.array_signals(n_chan, slope=5)
    with pytest.warns(UserWarning, match="nearly singular"):
        out = bsseval.score(ref, est, filter_length=filter_length, **dict(options, solver=solver))
    assert_close(out[:4], cases.direct(ref, est, filter_length), 1e-4)


@pytest.mark.parametrize("solver", ["cholesky", "levinson"])
def test_warning_as_in_matlab(solver, options):
    """The warning follows from the reciprocal condition number of the matrix."""
    ref, est = signals(shuffle=False)
    references = [cases.array_signals(n_chan, slope)[0][:, :3000] for n_chan in (2, 4) for slope in (0, 4, 6)]
    for level in (1e-3, 1e-6, 1e-9):
        difference, quiet = ref.copy(), ref.copy()
        difference[0, :, 1] = difference[0, :, 0] + level * difference[0, :, 1]
        quiet[1] *= level
        references += [difference, quiet]
    found = []
    for r in references:
        e = r + 0.1 * np.roll(r, 1, axis=1)
        x = np.concatenate([cases.delayed(s, 16) for s in r], axis=1)
        expected = 1 / np.linalg.cond(x.T @ x, 1) < np.finfo(float).eps
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            bsseval.score(r, e, filter_length=16, find_permutation=False, **dict(options, solver=solver))
        assert bool(caught) == expected
        found.append(expected)
    assert 0 < sum(found) < len(found)


@pytest.mark.parametrize("solver", ["cholesky", "levinson"])
def test_warning_for_a_special_matrix(solver, options):
    """The estimate of the condition number needs the vector with alternating signs for this matrix."""
    ref, small = np.zeros((1, 1024, 4)), 2.0**-26
    ref[0, 0, 0], ref[0, 512, 1:3], ref[0, 768, 3] = 1, 1, 1000
    ref[0, 256, 1:3] = small, -small
    with pytest.warns(UserWarning, match="nearly singular"):
        bsseval.score(ref, ref + 0.1, filter_length=1, **dict(options, solver=solver))


@pytest.mark.parametrize("solver", ["cholesky", "levinson"])
@pytest.mark.parametrize("seed", range(4))
def test_nearly_equal_reference_channels(seed, solver, options):
    """Without a warning, the errors must be small."""
    rng = np.random.default_rng(seed)
    ref = rng.normal(size=(2, 1000, 2))
    ref[0, :, 1] = ref[0, :, 0] + 1e-5 * ref[0, :, 1]
    est = ref + 0.01 * ref[::-1] + 0.01 * rng.normal(size=ref.shape)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = bsseval.score(ref, est, filter_length=1, find_permutation=False, **dict(options, solver=solver))
    assert_close(out[:4], cases.direct(ref, est, 1), 1e-4)


@pytest.mark.parametrize("solver", ["cholesky", "levinson"])
def test_estimate_without_target(solver, options):
    """A projection that consists of rounding errors must not cause a warning."""
    rng = np.random.default_rng(0)
    ref = np.zeros((2, 2100, 2))
    ref[0, :1000], ref[1, 1100:] = rng.normal(size=(2, 1000, 2))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        est = ref * (1 + 0.1 * rng.normal(size=ref.shape))
        out = bsseval.score(ref, est[::-1], filter_length=16, **dict(options, solver=solver))
    assert out.permutation.tolist() == [1, 0]


def test_estimates_converge_separately(options):
    """An estimate that is not finite does not change the accuracy of the other estimates."""
    ref, est = (torch.tensor(x)[None] for x in cases.array_signals(4, 6))
    call = dict(filter_length=64, find_permutation=False, reduction="none", solver=options["solver"])
    want = bsseval.bss_eval_loss(est, ref, "sar", **call)
    est[0, 1, 100] = float("nan")
    got = bsseval.bss_eval_loss(est, ref, "sar", **call)
    assert bool(got[0, 1].isnan()) and float((got[0, 0] - want[0, 0]).abs()) <= 1e-9


def test_all_shifts_fail_for_one_matrix(options, monkeypatch):
    """If all attempted shifts fail for one matrix, only the solution of this system is NaN."""
    c = torch.tensor([[[1.0, 1.0], [1.0, 1.0]], [[1.0, 2.0], [2.0, 1.0]]], dtype=torch.float64)[..., None]
    c, d = c.to(options["device"]), torch.ones(2, 1, 2, 1, dtype=torch.float64, device=options["device"])
    for size in (solvers.MAX_FACTOR_BYTES, 1):
        monkeypatch.setattr(solvers, "MAX_FACTOR_BYTES", size)
        with pytest.warns(UserWarning, match="nearly singular"):
            x = solve(c, d, "cholesky")
        assert float((x[0].sum() - 1).abs()) <= 1e-9  # both equations: x0 + x1 = 1
        assert bool(x[1].isnan().all())


def test_only_the_difficult_frames_change_solver(options, monkeypatch):
    ref, est = signals(n_smp=4000, shuffle=False)
    alone = [
        bsseval.score(ref[:, t : t + 1000], est[:, t : t + 1000], filter_length=16, **options)
        for t in (0, 1000, 3000)
    ]
    ref[1, 2000:3000, 1] = ref[1, 2000:3000, 0]
    sizes = []
    plain = solvers.cholesky_inverse
    monkeypatch.setattr(
        solvers, "cholesky_inverse", lambda c, shift: (sizes.append(len(c)), plain(c, shift))[1]
    )
    out = bsseval.score(ref, est, frame_length=1000, filter_length=16, **dict(options, solver="levinson"))
    assert sizes and max(sizes) == 1
    for t, want in zip((0, 1, 3), alone):
        assert_close([x[:, t] for x in out[:4]], want[:4], 1e-9)
    assert_close([x[:, 2] for x in out[:4]], cases.direct(ref[:, 2000:3000], est[:, 2000:3000], 16), 1e-9)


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
        solve(c, d, solver).backward(grad)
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


def test_equal_reference_channels(options):
    """Exact zeros in the recursion must not cause an error."""
    rng = np.random.default_rng(0)
    ref = np.repeat(rng.integers(-3, 4, size=(1, 256, 1)).astype(float), 2, axis=2)
    ref[:, :16] = ref[:, -16:] = 0
    options = dict(options, filter_length=4, find_permutation=False)
    est = rng.normal(size=ref.shape)
    for solver in ("cholesky", "levinson"):
        got = bsseval.score(ref, est, **dict(options, solver=solver))
        assert_close(got[:4], cases.direct(ref, est, 4), 1e-9)


def test_dependent_channels_of_another_source(options, recwarn):
    """The projections on one source do not depend on the other sources, even if these are dependent."""
    ref, est = signals(shuffle=False)
    changed = ref.copy()
    changed[0, :, 1] = changed[0, :, 0]
    options = dict(options, solver="levinson", filter_length=17, find_permutation=False)
    want, got = ([bsseval.score(x, est, **options).isr[1:]] for x in (ref, changed))
    assert_close(got, want, 1e-12)


def test_equal_reference_channels_with_one_tap(options):
    """The recursion can give a very small number instead of the exact zero, and must not be used then."""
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
    """The levels of the estimates and of the reference channels do not change the accuracy."""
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
        for scale in (-60, 0):  # the level of the signals does not change the condition number
            bsseval.score(*signals(scale=scale), filter_length=64, **options)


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
