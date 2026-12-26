"""Tests of the gradients of the metrics and of the training loss."""

import os
import subprocess
import sys
import warnings

import cases
import numpy as np
import pytest
import torch
from helpers import assert_close, make_batch, signals

import torch_bsseval as bsseval


# --- gradients ------------------------------------------------------------
def test_gradients_match_finite_differences():
    ref, est = cases.make_signals(2, 2, 300)
    ref = torch.tensor(ref, dtype=torch.float64)
    est = torch.tensor(est, dtype=torch.float64, requires_grad=True)
    for sources in (False, True):

        def f(x, which):
            out = bsseval.bss_eval(
                ref if which == "est" else x,
                x if which == "est" else est.detach(),
                np.inf,
                np.inf,
                False,
                8,
                True,
                sources,
                diagonal_loading=0.0,
                device="cpu",
                differentiable=True,
            )
            return torch.stack([out[0], out[2], out[3]] + ([] if sources else [out[1]]))

        assert torch.autograd.gradcheck(
            lambda x: f(x, "est"), (est,), eps=1e-4, atol=1e-5, rtol=1e-4, fast_mode=True
        )
        r = ref.clone().requires_grad_(True)
        assert torch.autograd.gradcheck(
            lambda x: f(x, "ref"), (r,), eps=1e-4, atol=1e-5, rtol=1e-4, fast_mode=True
        )


def test_gradients_of_the_fast_solvers(options):
    """With implicit differentiation, all solvers give the scores and gradients of the Cholesky solver."""
    device = options["device"]
    ref, est = make_batch(n_items=2, n_smp=1200)
    for name, sources, permutation in (
        ("sir", False, False),
        ("sar", False, True),
        ("isr", False, False),
        ("sdr", True, False),
        ("sir", True, True),
        ("sar", True, False),
    ):
        grads, values = {}, {}
        for s in ("cholesky", "levinson"):
            e = torch.tensor(est, device=device, requires_grad=True)
            r = torch.tensor(ref, device=device, requires_grad=True)
            loss = bsseval.bss_eval_loss(
                e,
                r,
                name,
                criteria="sources" if sources else "images",
                find_permutation=permutation,
                filter_length=24,
                reduction="none",
                solver=s,
            )
            values[s] = loss.detach()
            (loss * torch.arange(1, loss.numel() + 1, device=device).reshape(loss.shape)).sum().backward()
            grads[s] = (e.grad, r.grad)
        assert float((values["levinson"] - values["cholesky"]).abs().max()) <= 1e-9
        # the scores are bitwise identical to those without gradients
        with torch.no_grad():
            plain = bsseval.bss_eval_loss(
                torch.tensor(est, device=device),
                torch.tensor(ref, device=device),
                name,
                criteria="sources" if sources else "images",
                find_permutation=permutation,
                filter_length=24,
                reduction="none",
                solver="levinson",
            )
        assert torch.equal(plain, values["levinson"])
        for got, want in zip(grads["levinson"], grads["cholesky"]):
            assert torch.isfinite(got).all() and float(want.abs().max()) > 0
            assert float((got - want).abs().max()) <= 1e-7 * float(want.abs().max()), (
                name,
                sources,
                permutation,
            )
    # finite differences, on a small case
    ref, est = make_batch(n_items=1, n_smp=200)
    ref = torch.tensor(ref, device=device)
    est = torch.tensor(est, device=device, requires_grad=True)
    for name, sources in (("sir", False), ("sar", True)):
        f = lambda x: bsseval.bss_eval_loss(
            x,
            ref,
            name,
            criteria="sources" if sources else "images",
            filter_length=6,
            reduction="none",
            solver="levinson",
        )
        assert torch.autograd.gradcheck(f, (est,), eps=1e-4, atol=1e-5, rtol=1e-4, fast_mode=True)
        g = lambda x: bsseval.bss_eval_loss(
            est.detach(),
            x,
            name,
            criteria="sources" if sources else "images",
            filter_length=6,
            reduction="none",
            solver="levinson",
        )
        assert torch.autograd.gradcheck(
            g, (ref.clone().requires_grad_(True),), eps=1e-4, atol=1e-5, rtol=1e-4, fast_mode=True
        )


def test_gradient_with_dependent_references(options):
    ref, est = signals(shuffle=False)
    ref[1, :, 1] = ref[1, :, 0]
    e = torch.tensor(est, requires_grad=True)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="torch_bsseval: the matrix")
        bsseval.bss_eval_loss(e[None], torch.tensor(ref)[None], "sir", filter_length=16).backward()
    assert torch.isfinite(e.grad).all() and e.grad.abs().sum() > 0


def test_differentiable_with_frames_and_permutation(options):
    ref, est = signals()
    est = torch.tensor(est, requires_grad=True)
    plain = bsseval.bss_eval(ref, est.detach(), 1000, 800, True, 64, False, **options)
    out = bsseval.bss_eval(ref, est, 1000, 800, True, 64, False, differentiable=True, **options)
    assert all(isinstance(x, torch.Tensor) for x in out[:4]) and isinstance(out[4], np.ndarray)
    assert_close([x.detach().cpu().numpy() for x in out[:4]] + [out[4]], plain, 1e-10)
    out[0].mean().backward()
    assert est.grad.shape == est.shape and torch.isfinite(est.grad).all() and est.grad.abs().sum() > 0
    # evaluate, with float32 signals: ``differentiable`` decides, not the present state of autograd
    short = est.detach().float()[:, :2500].requires_grad_()
    with torch.no_grad():
        sdr = bsseval.evaluate(ref, short, 1000, 800, differentiable=True, **options)[0]
    sdr.mean().backward()
    assert torch.isfinite(short.grad).all() and short.grad.abs().sum() > 0


# --- training loss --------------------------------------------------------
@pytest.mark.parametrize("sources", [False, True])
@pytest.mark.parametrize("permutation", [False, True])
def test_loss_is_minus_the_metric(sources, permutation, options):
    ref, est = make_batch()
    device = options["device"]
    opt = {k: v for k, v in options.items() if k not in ("device",)}
    criteria = "sources" if sources else "images"
    for i, name in enumerate(("sdr", "isr", "sir", "sar")):
        if sources and name == "isr":
            with pytest.raises(ValueError):
                bsseval.bss_eval_loss(
                    torch.tensor(est, device=device),
                    torch.tensor(ref, device=device),
                    name,
                    criteria="sources",
                )
            continue
        loss = bsseval.bss_eval_loss(
            torch.tensor(est, device=device),
            torch.tensor(ref, device=device),
            name,
            find_permutation=permutation,
            filter_length=64,
            criteria=criteria,
            reduction="none",
            **opt,
        )
        assert loss.shape == (3, 2)
        for b in range(3):
            want = bsseval.bss_eval(
                ref[b],
                est[b],
                np.inf,
                np.inf,
                permutation,
                64,
                True,
                sources,
                diagonal_loading=0.0,
                **options,
            )
            assert np.abs(-loss[b].cpu().numpy() - want[i][:, 0]).max() <= 1e-9
        one = bsseval.bss_eval_loss(
            torch.tensor(est[:1], device=device),
            torch.tensor(ref[:1], device=device),
            name,
            find_permutation=permutation,
            filter_length=64,
            criteria=criteria,
            reduction="none",
            **opt,
        )
        assert one.shape == (1, 2) and torch.allclose(one[0], loss[0], atol=1e-9, rtol=0)
        mean = bsseval.BSSEvalLoss(
            name, find_permutation=permutation, filter_length=64, criteria=criteria, **opt
        )(torch.tensor(est, device=device), torch.tensor(ref, device=device))
        assert mean.ndim == 0 and abs(float(mean) - float(loss.mean())) <= 1e-9


def test_loss_gradients_match_finite_differences():
    ref, est = make_batch(n_items=2, n_smp=200)
    ref = torch.tensor(ref)
    est = torch.tensor(est, requires_grad=True)
    for name, sources, permutation in (
        ("sdr", False, False),
        ("sdr", False, True),
        ("sdr", True, False),
        ("isr", False, False),
        ("sir", False, True),
        ("sar", False, False),
        ("sar", True, True),
    ):
        f = lambda x: bsseval.bss_eval_loss(
            x,
            ref,
            name,
            find_permutation=permutation,
            filter_length=6,
            criteria="sources" if sources else "images",
            reduction="none",
        )
        assert torch.autograd.gradcheck(f, (est,), eps=1e-4, atol=1e-5, rtol=1e-4, fast_mode=True), (
            name,
            sources,
            permutation,
        )


@pytest.mark.parametrize("solver", ["levinson", "cholesky"])
def test_second_derivatives_match_finite_differences(solver):
    ref, est = (torch.tensor(x) for x in make_batch(n_items=1, n_smp=100))
    inputs = [(x / x.abs().max()).requires_grad_() for x in (est, ref)]
    for name, criteria in (("sdr", "images"), ("isr", "images"), ("sir", "images"), ("sar", "sources")):
        f = lambda x, y: bsseval.bss_eval_loss(x, y, name, criteria=criteria, filter_length=3, solver=solver)
        assert torch.autograd.gradgradcheck(f, inputs, atol=1e-4, rtol=1e-4, fast_mode=True)


def test_loss_in_a_training_step(options):
    """The loss of float32 inputs is float32, and a few steps of gradient descent improve each metric."""
    ref, est = make_batch(n_items=2, n_smp=1200)
    device = options["device"]
    ref = torch.tensor(ref, dtype=torch.float32, device=device)
    for name, sources in (("sdr", False), ("sir", False), ("sar", False), ("sdr", True)):
        param = torch.nn.Parameter(torch.tensor(est, dtype=torch.float32, device=device))
        loss_fn = bsseval.BSSEvalLoss(
            name, criteria="sources" if sources else "images", find_permutation=True, filter_length=32
        )
        optimizer = torch.optim.Adam([param], lr=1e-2)
        history = []
        for _ in range(8):
            optimizer.zero_grad()
            loss = loss_fn(param, ref)
            assert loss.dtype == torch.float32 and loss.ndim == 0
            loss.backward()
            assert torch.isfinite(param.grad).all()
            optimizer.step()
            history.append(loss.item())
        assert history[-1] < history[0], (name, history)
    assert "sdr" in repr(loss_fn)


def test_loss_refuses_what_it_cannot_evaluate():
    ref, est = make_batch(n_items=2, n_smp=500)
    ref, est = torch.tensor(ref), torch.tensor(est)
    silent = ref.clone()
    silent[1, 0] = 0
    with pytest.raises(ValueError):
        bsseval.bss_eval_loss(est, silent)
    with pytest.raises(ValueError):
        bsseval.bss_eval_loss(silent, ref)
    with pytest.raises(ValueError):
        bsseval.bss_eval_loss(est[:, :, :400], ref)
    with pytest.raises(ValueError):
        bsseval.bss_eval_loss(est[0], ref[0])
    with pytest.raises(ValueError):
        bsseval.bss_eval_loss(est, ref, "snr")
    with pytest.raises(ValueError):
        bsseval.bss_eval_loss(est, ref, reduction="median")
    with pytest.raises(ValueError):
        bsseval.bss_eval_loss(est, ref, criteria="both")
    with pytest.raises(ValueError):
        bsseval.bss_eval_loss(est, ref, filter_length=0)
    assert bsseval.bss_eval_loss(est, ref, reduction="sum").ndim == 0


def test_large_batches_after_set_num_threads():
    """PyTorch with MKL can hang in the factorization of a batch after torch.set_num_threads.

    The test runs in another process with a time limit.
    """
    code = (
        "import torch; torch.set_num_threads(2)\n"
        "import torch_bsseval, cases\n"
        "ref, est = cases.make_signals(2, 2, 8000)\n"
        "for solver in torch_bsseval.solver.SOLVERS:\n"
        "    torch_bsseval.score(\n"
        "        ref, est, frame_length=1000, filter_length=128, solver=solver, device='cpu')\n"
    )
    folders = os.pathsep.join(
        [
            os.path.dirname(os.path.abspath(cases.__file__)),
            os.path.dirname(os.path.dirname(os.path.abspath(bsseval.__file__))),
        ]
    )
    subprocess.run(
        [sys.executable, "-c", code], check=True, timeout=120, env=dict(os.environ, PYTHONPATH=folders)
    )
