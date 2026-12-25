"""Evaluation of estimated sources: frames, silent sources, permutation search, several estimates."""

import collections
import itertools

import numpy as np
import torch

from .decomposition import batch_size, distortion_filters, energy_ratios
from .solver import check_options

#: museval adds this value to the diagonal of the matrix of the normal equations.
MUSEVAL_DIAGONAL_LOADING = float(np.finfo(np.float64).eps)

#: The result of ``score``.  Unpack it (``sdr, isr, sir, sar, permutation = result``) or use the names.
Result = collections.namedtuple("Result", ["sdr", "isr", "sir", "sar", "permutation"])

#: The settings that ``same_as`` selects in ``score``: filters, find_permutation, diagonal_loading.
#: If find_permutation is None, ``score`` searches on a whole signal but not in frames, as mir_eval does.
SAME_AS = {
    "matlab": ("per_frame", None, 0.0),  # bss_eval_images.m and bss_eval_sources.m of BSS Eval 3.0
    "mir_eval": ("per_frame", None, 0.0),  # mir_eval.separation
    "museval": ("whole_signal", False, MUSEVAL_DIAGONAL_LOADING),  # evaluate and metrics.bss_eval
}


def score(
    reference,
    estimate,
    *,
    criteria="images",
    frame_length=None,
    hop_length=None,
    filters=None,
    find_permutation=None,
    filter_length=512,
    diagonal_loading=None,
    same_as=None,
    solver="auto",
    device=None,
    differentiable=False,
):
    """Compute the BSS Eval metrics, with one set of argument names for all settings.

    ::

        score(reference, estimate)                                         # bss_eval_images
        score(reference, estimate, criteria="sources")                     # bss_eval_sources
        score(reference, estimate, frame_length=44100)                     # bss_eval_images in frames
        score(reference, estimate, frame_length=44100, same_as="museval")  # museval.evaluate
        score(reference, {"iva": iva, "ilrma": ilrma})                     # several estimates

    Parameters
    ----------
    reference, estimate : array or tensor
        The reference sources and the estimated sources, ``(n_src, n_samples, n_chan)``.
        ``estimate`` can also be a dictionary of several estimates.  The result
        is then a dictionary with the same keys.  Each value is equal, within
        rounding errors, to the result of a separate call with that estimate.
        One call is faster, because the computations that depend only on the
        reference are done once.
    criteria : {"images", "sources"}
        The definition of the metrics.  "images": as ``bss_eval_images``, for
        source images.  "sources": as ``bss_eval_sources``, where a filtered
        version of the reference source counts as correct.  The ISR is then NaN.
    frame_length, hop_length : int or float, optional
        Frame length and hop length in samples.  Without ``frame_length``,
        the whole signal is one frame.  Without ``hop_length``, the frames do
        not overlap.
    filters : {"per_frame", "whole_signal"}
        Where the distortion filters are computed: in each frame (BSS Eval 3,
        the default) or once on the whole signal (BSS Eval 4).
    find_permutation : bool
        Search for the permutation of the estimated sources with the highest
        mean SIR.  The default is that of mir_eval: ``True`` for the whole
        signal and ``False`` for frames.  In frames, the permutation can change
        from frame to frame.
    filter_length : int
        Length of the distortion filters in taps, 512 in BSS Eval.
    diagonal_loading : float
        Value added to the diagonal of the matrix of the normal equations.
        Default: 0.  museval adds ``MUSEVAL_DIAGONAL_LOADING``, the float64
        epsilon.  Its effect is usually negligible, unless the signals are very
        small, the matrix is nearly singular or the estimate is almost perfect.
    same_as : {"matlab", "mir_eval", "museval"}, optional
        Use the settings of one implementation.  This argument sets ``filters``,
        ``find_permutation`` and ``diagonal_loading`` if they are not given.
        "matlab" and "mir_eval" select the defaults above.  "museval" selects
        "whole_signal", ``False`` and ``MUSEVAL_DIAGONAL_LOADING``.  This argument
        does not set ``frame_length`` or ``hop_length``.  It also selects the
        rules for special cases:

        - "matlab": silent sources are not an error, and 0 / 0 is NaN.  If
          several permutations are equally good, the first one in the order of
          MATLAB's ``perms`` is used.
        - "mir_eval": if the signal has fewer than two frames, the whole signal
          is evaluated.  In frames with a silent source, the permutation is NaN.
    solver : {"auto", "levinson", "cholesky"}
        The solver of the normal equations.  All solvers use iterative refinement
        in float64 and agree within rounding errors, but their speed is different.
        "levinson" uses the block-Toeplitz structure of the matrix (block
        Levinson recursion and FFTs) and does not build the matrix.  "cholesky"
        builds the matrix and computes its Cholesky factorization.  "levinson"
        also changes to this method if the matrix is nearly singular.  "auto"
        selects the solver from the size of the matrix.
    device : torch.device or str, optional
        Default: the device of the first tensor.  For NumPy arrays, the default
        is the GPU if there is one.  The device must support float64.
    differentiable : bool
        Return the metrics as tensors, with gradients to the inputs that require
        them.

    Returns
    -------
    Result
        ``(sdr, isr, sir, sar, permutation)``, also by name: ``result.sdr``.
        The metrics have the shape ``(n_src,)``, or ``(n_src, n_frames)`` with
        ``frame_length``.  ``permutation[j]`` is the index of the estimated
        source that belongs to reference source ``j``.  It has a frame axis only
        with ``frame_length`` and ``filters="per_frame"``.
    """
    if same_as is not None and same_as not in SAME_AS:
        raise ValueError(f"same_as must be one of {', '.join(map(repr, SAME_AS))}")
    like = SAME_AS[same_as or "matlab"]
    filters = like[0] if filters is None else filters
    find_permutation = like[1] if find_permutation is None else find_permutation
    find_permutation = frame_length is None if find_permutation is None else bool(find_permutation)
    diagonal_loading = like[2] if diagonal_loading is None else diagonal_loading
    if criteria not in ("images", "sources"):
        raise ValueError('criteria must be "images" or "sources"')
    if filters not in ("per_frame", "whole_signal"):
        raise ValueError('filters must be "per_frame" or "whole_signal"')
    if frame_length is None and hop_length is not None:
        raise ValueError("hop_length needs frame_length")
    whole = frame_length is None
    window = np.inf if whole else frame_length
    hop = window if hop_length is None else hop_length
    if same_as == "mir_eval" and not whole:
        window, hop = _mir_eval_frames(reference, window, hop)
    with torch.set_grad_enabled(bool(differentiable)):
        out = evaluate_signals(
            reference,
            estimate,
            window,
            hop,
            find_permutation=find_permutation,
            filter_length=int(filter_length),
            filter_per_frame=filters == "per_frame",
            sources=criteria == "sources",
            diagonal_loading=float(diagonal_loading),
            solver=solver,
            device=device,
            differentiable=differentiable,
            convention=same_as,
        )

    def result(x):
        sdr, isr, sir, sar, permutation = x
        if whole and sdr.ndim == 2:
            sdr, isr, sir, sar = sdr[:, 0], isr[:, 0], sir[:, 0], sar[:, 0]
        if permutation.ndim == 2 and (whole or filters == "whole_signal"):
            permutation = permutation[:, 0]
        return Result(sdr, isr, sir, sar, permutation)

    return {name: result(x) for name, x in out.items()} if isinstance(out, dict) else result(out)


def _mir_eval_frames(reference, window, hop):
    """Window and hop for the frames of mir_eval: the whole signal if it has fewer than two frames."""
    shape = np.shape(reference)
    length = shape[1] if len(shape) > 1 else shape[0]
    return (window, hop) if (length - window + hop) // hop >= 2 else (np.inf, np.inf)


def to_tensor(x):
    """Return a tensor unchanged and copy other data to a tensor (NumPy views can have negative strides)."""
    return x if isinstance(x, torch.Tensor) else torch.from_numpy(np.array(x, order="C"))


def find_device(reference, estimate, device=None):
    """The given device, else the device of the first tensor, else the GPU if there is one, else the CPU."""
    if device is None:
        signals = [reference, *(estimate.values() if isinstance(estimate, dict) else [estimate])]
        tensors = [x for x in signals if isinstance(x, torch.Tensor)]
        device = tensors[0].device if tensors else ("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _zero_unusable(e):
    """Set estimates with NaN or infinite samples to zero.  Returns e (..., C, T) and a mask (...).

    The mask is true for estimates in which all samples are finite.  The scores of the others are NaN.
    With their samples in the equations, the gradient of the references would be NaN for all estimates.
    """
    usable = e.isfinite().flatten(-2).all(dim=-1)
    return (e if bool(usable.all()) else torch.where(usable[..., None, None], e, 0.0)), usable


def _as_3d(x, device):
    x = to_tensor(x).to(device=device, dtype=torch.float64)
    if x.ndim == 1:
        x = x[None, :, None]
    elif x.ndim == 2:
        x = x[:, :, None]
    return x


def _frames(window, hop, length):
    """Start and end of each frame, with the framing rules of museval."""
    if not window >= 1:
        raise ValueError("the frame length must be at least one sample")
    if window >= length:
        return [(0, length)]
    n = (length - window + hop) / hop if hop > 0 else float("nan")
    if not np.isfinite(n) or n < 1:
        raise ValueError("the hop length must be positive and finite if the signal is longer than a frame")
    return [
        (int(np.floor(t * hop)), int(np.floor(min(t * hop + window, length))))
        for t in range(int(np.floor(n)))
    ]


def _silent(x, frames):
    """Mask of the frames with a silent source.  As in museval, the sum of its channels is zero there."""
    count = torch.nn.functional.pad((x.sum(dim=2) != 0).cumsum(dim=1), (1, 0))  # (sources, samples + 1)
    start, stop = torch.tensor(frames, device=x.device).unbind(1)
    return (count[:, stop] == count[:, start]).any(dim=0).cpu().numpy()


def permutations(n, matlab=False):
    """All permutations of n sources, in the order of itertools or of MATLAB's ``perms``.

    If several permutations are equally good, the first one is used.
    """
    listed = list(itertools.permutations(range(n)))
    return np.array(listed[::-1] if matlab else listed, dtype=np.int64)


def matches(candidates):
    """The estimated sources that the permutations ``candidates`` assign to each reference source."""
    return [sorted(set(column)) for column in candidates.T]


def _best(mean_sir, matlab=False):
    """Index of the largest mean SIR.

    MATLAB's ``max`` ignores NaN.  NumPy's ``argmax`` returns the index of the first NaN, if there is one.
    """
    if matlab:
        mean_sir = mean_sir == np.fmax.reduce(mean_sir, axis=0)  # fmax ignores NaN
    return np.argmax(mean_sir, axis=0)


def evaluate_signals(
    ref,
    est,
    window,
    hop,
    *,
    find_permutation,
    filter_length,
    filter_per_frame,
    sources,
    diagonal_loading,
    solver,
    device,
    differentiable,
    convention=None,
):
    """The computation behind ``score`` and ``bss_eval``.

    ``convention`` selects the rules for special cases, as ``same_as`` in ``score``.  Returns
    (sdr, isr, sir, sar, permutation), or a dictionary of such results.
    """
    matlab = convention == "matlab"
    check_options(filter_length, solver)
    device = find_device(ref, est, device)
    many = isinstance(est, dict)  # several estimates of the same references: {name: estimate}
    ests = {name: _as_3d(x, device) for name, x in (est if many else {None: est}).items()}
    ref = _as_3d(ref, device)
    if not ests:
        return {}
    for x in ests.values():
        if ref.ndim > 3 or x.ndim > 3:
            raise ValueError("the signals must have at most 3 dimensions: (n_src, n_samples, n_chan)")
        if ref.shape != x.shape:
            raise ValueError(
                f"references {tuple(ref.shape)} and estimates {tuple(x.shape)} must have the same shape"
            )
    if ref.numel() == 0:
        results = {}
        for name, x in ests.items():
            scores = (ref - x).flatten()
            results[name] = (*[scores if differentiable else scores.cpu().numpy()] * 4, np.array([]))
        return results if many else results[None]

    S, T, _ = ref.shape
    frames = _frames(window, hop, T)
    if matlab:  # the MATLAB code does not look for silent sources
        silent = np.zeros((len(ests), len(frames)), dtype=bool)
    else:
        _refuse_silent_sources(ref, ests)
        silent = _silent(ref, frames) | np.stack([_silent(x, frames) for x in ests.values()])

    candidates = permutations(S, matlab) if find_permutation else np.arange(S)[None, :]
    # Several estimates are stacked as additional estimated sources.  The matrix of the normal equations
    # depends only on the references, so that each estimate only adds right-hand sides.
    targets = [[m * S + i for m in range(len(ests)) for i in js] for js in matches(candidates)]
    table = _score_pairs(
        ref,
        torch.cat(list(ests.values())),
        [None if x else f for f, x in zip(frames, silent.all(axis=0))],
        targets,
        filter_length,
        filter_per_frame,
        sources,
        diagonal_loading,
        solver,
        matlab,
    )

    results = {}
    for m, name in enumerate(ests):
        scores = table[..., m * S : (m + 1) * S].clone()
        scores[torch.from_numpy(silent[m]).to(device)] = float("nan")
        scores, permutation = best_permutation(scores, candidates, filter_per_frame, matlab)
        if convention == "mir_eval" and filter_per_frame and silent[m].any():
            permutation = np.where(silent[m], np.nan, permutation)
        results[name] = (*(scores if differentiable else scores.cpu().numpy()), permutation)
    return results if many else results[None]


def _refuse_silent_sources(ref, ests):
    names = [f"estimated source{'' if k is None else f' in {k!r}'}" for k in ests]
    for name, x in zip(["reference source", *names], [ref, *ests.values()]):
        if _silent(x, [(0, x.shape[1])])[0]:
            raise ValueError(f"at least one {name} is silent: the sum of its channels is zero at all samples")


def _score_pairs(ref, est, frames, targets, L, filter_per_frame, sources, loading, solver, matlab):
    """The scores of the estimated sources ``targets[j]`` for each reference source j.

    ref: (S, T, C), est: (Se, T, C).  Returns (frames, 4, S, Se), [frame, metric, reference, estimate].
    Scores that are not computed are NaN, for example those of the frames that are None.
    """
    S, _, C = ref.shape
    Se = len(est)
    r, e = ref.transpose(1, 2), est.transpose(1, 2)  # (sources, C, T)
    table = r.new_full((len(frames), 4, S, Se), float("nan"))
    usable = torch.ones(Se, dtype=torch.bool, device=r.device)
    filters = None
    if not filter_per_frame:  # one sample that is not finite affects the filters for all frames
        e, usable = _zero_unusable(e)
        filters = distortion_filters(r[None], e[None], L, targets, solver, loading)

    by_length = {}  # frames of the same length are evaluated in batches
    for t, frame in enumerate(frames):
        if frame is not None:
            by_length.setdefault(frame[1] - frame[0], []).append(t)
    for length, chosen in by_length.items():
        size = batch_size(S * C, Se * C, length, L, filter_per_frame)
        for i in range(0, len(chosen), size):
            batch = chosen[i : i + size]
            rb, eb = (torch.stack([x[..., slice(*frames[t])] for t in batch]) for x in (r, e))
            eb, usable_here = _zero_unusable(eb)
            w = distortion_filters(rb, eb, L, targets, solver, loading) if filter_per_frame else filters
            ratios = energy_ratios(rb, eb, w, targets, L, sources, matlab)
            table[batch] = torch.where((usable & usable_here)[:, None, None, :], ratios, float("nan"))
    return table


def best_permutation(scores, candidates, per_frame=True, matlab=False):
    """Select the permutation with the highest mean SIR.

    scores: (frames, 4, S, S).  Returns the selected scores (4, S, frames) and the permutation,
    (S, frames) or (S, 1).  The mean uses the same NumPy operations as museval.
    """
    n_frames, _, S, _ = scores.shape
    sir = scores[:, 2].detach().cpu().numpy().transpose(1, 2, 0)  # [reference, estimate, frame]
    with np.errstate(invalid="ignore"):
        chosen = [sir[np.arange(S), p, :] for p in candidates]
        mean_sir = np.stack(
            [np.mean(x, axis=0) if per_frame else np.mean(x, keepdims=True)[0] for x in chosen]
        )
    permutation = candidates[_best(mean_sir, matlab)].T
    pick = torch.from_numpy(np.broadcast_to(permutation, (S, n_frames)).copy()).to(scores.device)
    frame, source = torch.arange(n_frames, device=scores.device), torch.arange(S, device=scores.device)
    return scores[frame[None, :], :, source[:, None], pick].permute(2, 0, 1), permutation
