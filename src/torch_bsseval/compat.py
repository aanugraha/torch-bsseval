"""Functions with the names, arguments and results of ``museval`` and ``mir_eval.separation``.

All functions also have the arguments ``diagonal_loading``, ``solver``, ``device`` and ``differentiable``
of ``score``.  The functions of ``mir_eval`` also have ``filter_length``.
"""

import torch

from .evaluation import MUSEVAL_DIAGONAL_LOADING, as_3d, evaluate_signals, find_device, score


def bss_eval(
    reference_sources,
    estimated_sources,
    window=2 * 44100,
    hop=1.5 * 44100,
    compute_permutation=False,
    filters_len=512,
    framewise_filters=False,
    bsseval_sources_version=False,
    *,
    diagonal_loading=MUSEVAL_DIAGONAL_LOADING,
    solver="auto",
    device=None,
    differentiable=False,
):
    """Same arguments and results as ``museval.metrics.bss_eval`` (BSS Eval 4).

    Parameters
    ----------
    reference_sources, estimated_sources : array or tensor
        ``(n_src, n_samples, n_chan)``.  ``(n_src, n_samples)`` and
        ``(n_samples,)`` are read as mono.  ``estimated_sources`` can also be a
        dictionary of several estimates, as in ``score``.
    window, hop : int or float
        Frame length and hop length in samples.  ``window=inf`` gives one frame.
    compute_permutation : bool
        Search for the permutation of the estimated sources with the highest mean SIR.
        As in museval, the search has no effect without ``framewise_filters`` if a
        frame contains a silent source.
    filters_len : int
        Length of the distortion filters in taps, 512 in BSS Eval.
    framewise_filters : bool
        ``True`` computes the filters in each frame (BSS Eval 3), ``False``
        computes them once on the whole signal (BSS Eval 4).
    bsseval_sources_version : bool
        ``True`` gives the metrics of ``bss_eval_sources`` (the ISR is NaN),
        ``False`` the metrics of ``bss_eval_images``.
    diagonal_loading, solver, device, differentiable
        As in ``score``.  museval adds ``numpy.finfo(float).eps`` to the diagonal.

    Returns
    -------
    sdr, isr, sir, sar : ndarray, shape ``(n_src, n_frames)``
        The scores are NaN in frames with a silent source.
    perm : ndarray of int
        ``perm[j]`` is the index of the estimated source that belongs to
        reference source ``j``.  As in museval, the shape is
        ``(n_src, n_frames)`` with ``framewise_filters`` and ``(n_src, 1)``
        without.
    """
    with torch.set_grad_enabled(bool(differentiable)):
        return evaluate_signals(
            reference_sources,
            estimated_sources,
            window,
            hop,
            find_permutation=compute_permutation,
            filter_length=int(filters_len),
            filter_per_frame=framewise_filters,
            sources=bsseval_sources_version,
            diagonal_loading=float(diagonal_loading),
            solver=solver,
            device=device,
            differentiable=differentiable,
        )


def evaluate(references, estimates, win=1 * 44100, hop=1 * 44100, mode="v4", padding=True, **options):
    """Same arguments and results as ``museval.evaluate``.

    ``mode="v4"`` computes the filters once on the whole signal, and
    ``mode="v3"`` computes them in each frame.  With ``padding``, the estimates
    are truncated or zero-padded to the length of the references.

    Returns ``(sdr, isr, sir, sar)``, each of shape ``(n_src, n_frames)``.
    """
    device = options["device"] = find_device(references, estimates, options.get("device"))
    many = isinstance(estimates, dict)  # several estimates of the same references

    def fit(x):
        x = as_3d(x, device)
        missing = references.shape[1] - x.shape[1]  # if negative, pad truncates the signal
        return torch.nn.functional.pad(x, (0, 0, 0, missing)) if padding else x

    with torch.set_grad_enabled(bool(options.get("differentiable"))):
        references = as_3d(references, device)
        estimates = {name: fit(x) for name, x in estimates.items()} if many else fit(estimates)
    out = bss_eval(references, estimates, win, hop, False, 512, mode == "v3", False, **options)
    return {name: x[:4] for name, x in out.items()} if many else out[:4]


def bss_eval_images(reference_sources, estimated_sources, compute_permutation=True, **options):
    """Same arguments and results as ``mir_eval.separation.bss_eval_images``.

    These are the metrics of ``bss_eval_images.m`` in BSS Eval 3.0: BSS Eval 3
    for source images, on the whole signal.  With
    ``diagonal_loading=MUSEVAL_DIAGONAL_LOADING``, the scores are those of
    ``museval.metrics.bss_eval_images``, without its frame axis.

    Returns ``(sdr, isr, sir, sar, perm)``, each of shape ``(n_src,)``.
    """
    return _like_mir_eval("images", reference_sources, estimated_sources, compute_permutation, options)


def bss_eval_sources(reference_sources, estimated_sources, compute_permutation=True, **options):
    """Same arguments and results as ``mir_eval.separation.bss_eval_sources``.

    These are the metrics of ``bss_eval_sources.m`` in BSS Eval 3.0: BSS Eval 3
    for sources, on the whole signal.  The two original functions accept only
    mono signals.  This function also accepts multichannel signals.  With
    ``diagonal_loading=MUSEVAL_DIAGONAL_LOADING``, the scores are those of
    ``museval.metrics.bss_eval_sources``, without its frame axis.

    Returns ``(sdr, sir, sar, perm)``, each of shape ``(n_src,)``.
    """
    return _like_mir_eval("sources", reference_sources, estimated_sources, compute_permutation, options)


def bss_eval_images_framewise(
    reference_sources,
    estimated_sources,
    window=30 * 44100,
    hop=15 * 44100,
    compute_permutation=False,
    **options,
):
    """Same arguments and results as ``mir_eval.separation.bss_eval_images_framewise``.

    BSS Eval 3 for source images in frames, with filters computed in each
    frame.  As in mir_eval, the whole signal is evaluated if it has fewer than
    two frames.  All results are NaN in frames with a silent source.

    Returns ``(sdr, isr, sir, sar, perm)``, each of shape ``(n_src, n_frames)``.
    For empty signals, this function returns five empty arrays, but mir_eval 0.8.2
    returns only four.
    """
    signals = reference_sources, estimated_sources
    return _like_mir_eval("images", *signals, compute_permutation, options, window, hop)


def bss_eval_sources_framewise(
    reference_sources,
    estimated_sources,
    window=30 * 44100,
    hop=15 * 44100,
    compute_permutation=False,
    **options,
):
    """Same arguments and results as ``mir_eval.separation.bss_eval_sources_framewise``.

    As ``bss_eval_images_framewise``, for the metrics of ``bss_eval_sources``.

    Returns ``(sdr, sir, sar, perm)``, each of shape ``(n_src, n_frames)``.
    """
    signals = reference_sources, estimated_sources
    return _like_mir_eval("sources", *signals, compute_permutation, options, window, hop)


def _like_mir_eval(criteria, reference, estimate, compute_permutation, options, window=None, hop=None):
    out = score(
        reference,
        estimate,
        criteria=criteria,
        frame_length=window,
        hop_length=hop,
        find_permutation=compute_permutation,
        same_as="mir_eval",
        **options,
    )

    def result(x):
        return tuple(x) if criteria == "images" else (x.sdr, x.sir, x.sar, x.permutation)

    return {name: result(x) for name, x in out.items()} if isinstance(out, dict) else result(out)
