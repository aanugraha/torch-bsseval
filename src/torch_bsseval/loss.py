"""BSS Eval metrics as training losses."""

import numpy as np
import torch

from .decomposition import batch_size, db, distortion_filters, energy_ratios
from .evaluation import best_permutation, matches, permutations, to_tensor
from .solver import check_options


def bss_eval_loss(
    estimates,
    references,
    metric="sdr",
    *,
    criteria="images",
    find_permutation=False,
    filter_length=512,
    diagonal_loading=0.0,
    reduction="mean",
    solver="auto",
):
    """A BSS Eval metric as a training loss: the negative metric in dB.

    For finite signals, the loss of an item in the batch is the negative metric
    that ``score`` gives for this item with the same settings.

    Parameters
    ----------
    estimates, references : tensor
        ``(batch, n_src, n_samples, n_chan)``.  The estimates come first, as in
        the losses of PyTorch.
    metric : {"sdr", "isr", "sir", "sar"}
        The ISR is not defined for ``criteria="sources"``.
    criteria : {"images", "sources"}
        The definition of the metrics, as in ``score``.
    find_permutation : bool
        Search for the permutation of the estimated sources with the highest
        mean SIR, as BSS Eval does.  This is not always the permutation with the
        smallest loss.  ``False`` uses the estimated sources in the given order.
    filter_length : int
        Length of the distortion filters in taps, 512 in BSS Eval.  Shorter
        filters need less time, but they change the metrics that use filters.
    reduction : {"mean", "sum", "none"}
        "none" returns the loss of each source, ``(batch, n_src)``.
    diagonal_loading, solver
        As in ``score``.

    The computation runs in float64 on the device of ``estimates``.  The loss has
    the data type of ``estimates`` or, for integers, the default data type of
    PyTorch.  The SDR of ``criteria="images"`` does not need filters.  For this
    metric, filters are computed only for the permutation search, without
    gradients.  A silent source in an item causes a ``ValueError``.
    """
    if criteria not in ("images", "sources"):
        raise ValueError('criteria must be "images" or "sources"')
    sources = criteria == "sources"
    index = {"sdr": 0, "isr": 1, "sir": 2, "sar": 3}
    if metric not in index or (metric == "isr" and sources):
        raise ValueError("metric must be 'sdr', 'isr', 'sir' or 'sar' (no ISR for criteria=\"sources\")")
    if reduction not in ("mean", "sum", "none"):
        raise ValueError("reduction must be 'mean', 'sum' or 'none'")
    estimates = to_tensor(estimates)
    references = to_tensor(references).to(estimates.device)
    direct = metric == "sdr" and not sources
    L = int(filter_length)
    check_options(L, solver)
    if estimates.shape != references.shape or estimates.ndim != 4:
        raise ValueError(
            "estimates and references must have the same shape, (batch, n_src, n_samples, n_chan)"
        )
    out_dtype = estimates.dtype if estimates.is_floating_point() else torch.get_default_dtype()
    e, r = (x.to(torch.float64).transpose(2, 3) for x in (estimates, references))  # (B, S, C, T)
    B, S, C, T = r.shape
    for x, name in ((r, "reference"), (e, "estimated")):
        if bool((x.sum(dim=2) == 0).all(dim=2).any()):
            raise ValueError(
                f"at least one {name} source is silent: the sum of its channels is zero at all samples"
            )

    if find_permutation or not direct:
        candidates = permutations(S) if find_permutation else np.arange(S)[None, :]
        targets, step = matches(candidates), batch_size(S * C, S * C, T, L, True, e.device)
        tables = []
        with torch.set_grad_enabled(torch.is_grad_enabled() and not direct):
            for x, y in zip(r.split(step), e.split(step)):
                filters = distortion_filters(x, L, solver, diagonal_loading)(y, targets)
                tables.append(energy_ratios(x, y, filters, targets, L, sources))
            scores, permutation = best_permutation(torch.cat(tables), candidates)  # (4, S, B), (S, B)
        values = scores[index[metric]].T
        if direct:  # estimated sources in the order of the reference sources
            order = torch.from_numpy(permutation.T.copy()).to(e.device)
            e = e.gather(1, order[:, :, None, None].expand_as(e))
    if direct:
        values = db(r.square().sum(dim=(2, 3)), (e - r).square().sum(dim=(2, 3)))
    loss = -values
    if reduction == "mean":
        loss = loss.mean()
    elif reduction == "sum":
        loss = loss.sum()
    return loss.to(out_dtype)


class BSSEvalLoss(torch.nn.Module):
    """``bss_eval_loss`` as a module: ``loss = BSSEvalLoss("sdr")(estimates, references)``."""

    def __init__(self, metric="sdr", **options):
        super().__init__()
        self.metric, self.options = metric, options

    def forward(self, estimates, references):
        return bss_eval_loss(estimates, references, self.metric, **self.options)

    def extra_repr(self):
        return ", ".join([repr(self.metric), *(f"{name}={value!r}" for name, value in self.options.items())])
