"""BSS Eval (SDR, ISR, SIR, SAR) for audio source separation in PyTorch, on GPU or CPU.

The metrics are those of the MATLAB toolbox BSS Eval 3.0, ``mir_eval`` and ``museval`` (BSS Eval 4).

score                       all settings, with one set of argument names
bss_eval_loss, BSSEvalLoss  a metric as a training loss, for batches of signals

With the names, arguments and results of ``mir_eval.separation``:
bss_eval_images, bss_eval_sources, bss_eval_images_framewise, bss_eval_sources_framewise

With the names, arguments and results of ``museval.metrics.bss_eval`` and ``museval.evaluate``:
bss_eval, evaluate

Signals have the shape ``(n_src, n_samples, n_chan)``, as NumPy arrays or tensors.
"""

from .compat import (
    bss_eval,
    bss_eval_images,
    bss_eval_images_framewise,
    bss_eval_sources,
    bss_eval_sources_framewise,
    evaluate,
)
from .evaluation import MUSEVAL_DIAGONAL_LOADING, Result, score
from .loss import BSSEvalLoss, bss_eval_loss

__version__ = "0.1.1"
__all__ = [
    "score",
    "Result",
    "MUSEVAL_DIAGONAL_LOADING",
    "bss_eval_loss",
    "BSSEvalLoss",
    "bss_eval",
    "evaluate",
    "bss_eval_images",
    "bss_eval_images_framewise",
    "bss_eval_sources",
    "bss_eval_sources_framewise",
]
