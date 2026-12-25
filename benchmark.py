"""Measure the computation time of torch_bsseval for noise signals of a given size.

python benchmark.py 4 7 10                        # 4 sources, 7 channels, 10 s at 16 kHz
python benchmark.py 4 7 10 --estimates 13         # several estimates in one call
python benchmark.py 4 2 60 --frame-length 16000   # frames of 1 s
"""

import argparse
import functools
import statistics
import time

import numpy as np
import torch

import torch_bsseval as bsseval
from torch_bsseval.solver import SOLVERS


def signals(n_src, n_chan, n_samples, n_estimates):
    """Reverberant noise signals, and estimates with a gain error, interference and noise."""
    rng = np.random.default_rng(0)
    decay = np.exp(-np.arange(4000) / 600.0)
    reference = np.empty((n_src, n_samples, n_chan))
    for source in reference:
        dry = rng.standard_normal(n_samples + 4000)
        for c in range(n_chan):
            source[:, c] = np.convolve(dry, decay * rng.standard_normal(4000))[4000 : 4000 + n_samples]
    reference /= np.abs(reference).max()
    estimates = {}
    for i in range(n_estimates):
        noise = 0.05 * reference.std() * rng.standard_normal(reference.shape)
        estimates[i] = 0.9 * reference + 0.05 * (i + 1) * np.roll(reference, 1, axis=0) + noise
    return reference, estimates


def median_time(function, repeat, device):
    """Median time in seconds, without the first run."""
    times = []
    for _ in range(repeat + 1):
        start = time.perf_counter()
        function()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        times.append(time.perf_counter() - start)
    return statistics.median(times[1:])


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("n_src", type=int, nargs="?", default=4)
    parser.add_argument("n_chan", type=int, nargs="?", default=7)
    parser.add_argument("seconds", type=float, nargs="?", default=10.0)
    parser.add_argument("--fs", type=int, default=16000)
    parser.add_argument("--estimates", type=int, default=1)
    parser.add_argument("--frame-length", type=int, help="in samples; default: the whole signal")
    parser.add_argument("--solver", nargs="+", default=SOLVERS, choices=SOLVERS)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()

    device = torch.device(args.device)
    name = (
        torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else f"{torch.get_num_threads()} CPU threads"
    )
    print(f"torch_bsseval {bsseval.__version__}, torch {torch.__version__}, {name}")
    reference, estimates = signals(args.n_src, args.n_chan, int(args.seconds * args.fs), args.estimates)
    options = {"frame_length": args.frame_length, "device": device}
    for solver in args.solver:
        evaluate = functools.partial(bsseval.score, reference, estimates, solver=solver, **options)
        print(f"{solver:10s} {median_time(evaluate, args.repeat, device):8.3f} s")


if __name__ == "__main__":
    main()
