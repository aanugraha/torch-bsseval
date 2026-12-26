"""The BSS Eval decomposition: correlations, distortion filters and energy ratios, computed with FFTs."""

import torch

from .solver import prepare

#: Approximate limit in bytes for the largest arrays of a batch of frames or signal segments on a GPU.  Use a
#: smaller value if the GPU runs out of memory.
GPU_BATCH_BYTES = 2**31

#: The same limit on a CPU, where smaller batches are faster, because of the cache.
CPU_BATCH_BYTES = 2**27


def _items_per_batch(bytes_per_item, device):
    limit = CPU_BATCH_BYTES if device.type == "cpu" else GPU_BATCH_BYTES
    return max(1, limit // bytes_per_item)


def block_length(L):
    """FFT length for the signals: the smallest power of two that is at least 1024 and at least ``8 * L``."""
    return max(1024, 1 << (8 * L - 1).bit_length())


def batch_size(K, Ke, length, L, filters, device):
    """Number of frames in a batch."""
    bytes_per_frame = 8 * (8 * (K + Ke) * (length + block_length(L)) + 48 * filters * K**2 * L)
    return _items_per_batch(bytes_per_frame, device)


def _segments(x, start, stop, size, hop):
    """Segments of ``size`` samples, every ``hop`` samples, of x (..., T) from start to stop, zero-padded."""
    T = x.shape[-1]
    x = x[..., max(start, 0) : max(min(stop, T), 0)]
    before = max(-start, 0)
    return torch.nn.functional.pad(x, (before, stop - start - before - x.shape[-1])).unfold(-1, size, hop)


def _parts(n_smp, hop, bytes_per_segment, device):
    """Ranges of segments that are processed in one batch."""
    total = -(-n_smp // hop)
    step = _items_per_batch(bytes_per_segment, device)
    return [(i, min(i + step, total)) for i in range(0, total, step)]


def _matmul(a, b):
    """a @ b.  On a CPU, PyTorch multiplies a batch of matrices much faster if they are contiguous."""
    return a.resolve_conj().contiguous() @ b.resolve_conj().contiguous()


def _correlations(r, y, L):
    """Correlations of the channels r (B, K, T) with the channels y (B, M, T), for the lags -(L-1) .. L-1.

    Returns c (B, K, M, 2L - 1), where c[k, m, t + L - 1] = sum_n r_k[n] y_m[n + t].
    """
    B, K, T = r.shape
    # Each segment of r is correlated with y from L - 1 samples before it to L - 1 samples after it.  The
    # products are summed over the segments in the frequency domain.
    N = block_length(L)
    hop = N - 2 * (L - 1)
    spectrum = 0.0
    for i, stop in _parts(T, hop, 32 * B * (K + y.shape[1]) * N, r.device):
        inside = torch.nn.functional.pad(_segments(r, i * hop, stop * hop, hop, hop), (L - 1, L - 1))
        around = _segments(y, i * hop - (L - 1), (stop - 1) * hop + N - (L - 1), N, hop)
        U, V = (torch.fft.rfft(x).permute(0, 3, 2, 1) for x in (inside, around))  # (B, F, segments, channels)
        spectrum += _matmul(U.mH, V)  # (B, F, K, M)
    c = torch.fft.irfft(spectrum.permute(0, 2, 3, 1), n=N)
    return torch.cat([c[..., N - L + 1 :], c[..., :L]], dim=-1)


def distortion_filters(r, L, solver, loading):
    """The computation of the least-squares distortion filters for the references r (B, S, C, T) of B frames.

    Returns a function of the estimates e (B, Se, C, T) and of ``targets``.  The computations that
    depend only on the references are done once.  The function returns the spectra of two sets of filters:

    - (B, F, Se * C, S * C): the filters that project all estimates on all reference channels
    - for each reference j, (B, F, n * C, C): the filters that project the n estimates ``targets[j]``
      on this reference only
    """
    B, S, C, T = r.shape
    K = S * C
    r = r.reshape(B, K, T)
    c = _correlations(r, r, L)
    # as in the MATLAB code, the blocks above the diagonal are the transposed blocks below it
    lower = torch.ones(K, K, dtype=torch.bool, device=r.device).tril()
    c = torch.where(lower[..., None], c, c.transpose(1, 2).flip(-1))
    k = torch.arange(K, device=r.device)
    c[:, k, k, : L - 1] = c[:, k, k, L:].flip(-1)
    # A zero channel gives zero rows in the matrix.  With a positive number on the diagonal, its filters are
    # zero.  This is the minimum-norm least-squares solution.  The number is so small that the matrix is still
    # recognized as nearly singular, unless all channels are zero.
    zero = c[:, k, k, L - 1] + loading == 0
    diagonal = torch.zeros_like(c)
    diagonal[:, k, k, L - 1] = loading + zero.to(c.dtype) * torch.finfo(c.dtype).tiny
    c = c + diagonal

    own = [slice(j * C, (j + 1) * C) for j in range(S)]
    matrices = [c, torch.cat([c[:, x, x] for x in own])] if S > 1 else [c]
    solve_every, *solve_own = prepare(matrices, solver)

    def filters(e, targets):
        d = _correlations(r, e.reshape(B, -1, T), L)[..., L - 1 :].permute(0, 3, 1, 2)
        every = _spectra(solve_every(d), L)
        if S == 1:  # the two projections are identical, so that the SIR is exactly infinite
            return every, [every]
        columns = [[m * C + i for m in js for i in range(C)] for js in targets]
        d = torch.cat([d[:, :, i][..., m] for i, m in zip(own, columns)])
        return every, list(_spectra(solve_own[0](d), L).chunk(S))

    return filters


def _spectra(w, L):
    """The spectra (B, F, M, k) of the filters w (B, L, k, M)."""
    return torch.fft.rfft(w, n=block_length(L), dim=1).transpose(2, 3)


def energy_ratios(r, e, filters, targets, L, sources_version, matlab=False):
    """Energy ratios of the decomposition.  Returns (B, 4, S, Se), [frame, metric, reference, estimate].

    The estimate e is projected on the reference s with delays of 0 .. L - 1 samples, which gives p, and
    on all references with these delays, which gives q.  The spatial distortion is p - s, the
    interference is q - p, and the artifacts are e - q.
    """
    B, S, C, T = r.shape
    Se = e.shape[1]
    every, own = filters
    N = block_length(L)
    hop = N - (L - 1)

    def project(w, X):  # (B, F, n * C, channels), (B, F, channels, segments) -> (B, n, C, segments, samples)
        y = torch.fft.irfft(_matmul(w, X).permute(0, 2, 3, 1), n=N)[..., L - 1 :]
        return y.unflatten(1, (-1, C))

    def energy(x):  # (B, sources, C, segments, samples)
        return x.square().sum(dim=(2, 3, 4))

    r = r.reshape(B, S * C, T)
    names = ("target", "projection", "interference", "artifacts", "distortion")
    sums = {name: [0.0] * S for name in names}
    # The signals are filtered with the overlap-save method.  The energies are summed over the segments.
    for i, stop in _parts(T + L - 1, hop, 32 * B * (S + 2 * Se) * C * N, r.device):
        x = _segments(r, i * hop - (L - 1), stop * hop, N, hop)  # (B, S * C, segments, N)
        X = torch.fft.rfft(x).permute(0, 3, 1, 2)  # (B, F, S * C, segments)
        estimate = _segments(e, i * hop, stop * hop, hop, hop)  # (B, Se, C, segments, samples)
        q = project(every, X)
        projection, artifacts = energy(q), energy(estimate - q)
        for j in range(S):
            js, channels = targets[j], slice(j * C, (j + 1) * C)
            q_j = q if len(js) == Se else q[:, js]
            p = q_j if S == 1 else project(own[j], X[:, :, channels])
            if sources_version:
                distortion = energy((estimate if len(js) == Se else estimate[:, js]) - p)
            else:
                distortion = energy(p - x[:, None, channels, :, L - 1 :])
            energies = (energy(p), projection[:, js], energy(q_j - p), artifacts[:, js], distortion)
            for name, value in zip(names, energies):
                sums[name][j] = sums[name][j] + value

    out = r.new_full((B, 4, S, Se), float("nan"))
    r = r.reshape(B, S, C, T)
    for j in range(S):
        js = targets[j]
        target, projection, interference, artifacts, distortion = (sums[name][j] for name in names)
        if sources_version:
            out[:, 0, j, js] = db(target, distortion, matlab)
        else:
            source = r[:, j].square().sum(dim=(1, 2))[:, None]
            out[:, 0, j, js] = db(source, (e[:, js] - r[:, j : j + 1]).square().sum(dim=(2, 3)), matlab)
            out[:, 1, j, js] = db(source, distortion, matlab)
        out[:, 2, j, js] = db(target, interference, matlab)
        out[:, 3, j, js] = db(projection, artifacts, matlab)
    return out


def db(num, den, matlab=False):
    """10 log10(num / den).  If den is zero: +inf as in mir_eval and museval, but NaN for 0 / 0 in MATLAB."""
    # Infinite and undefined values are not in the graph, because their derivatives would make the
    # gradients of the other metrics NaN.
    with torch.no_grad():
        special = 10.0 * torch.log10(num / den)
        regular = special.isfinite()
        if not matlab:
            special = torch.where(den == 0, float("inf"), special)
    one = torch.ones_like(den)
    return torch.where(
        regular, 10.0 * torch.log10(torch.where(regular, num, one) / torch.where(regular, den, one)), special
    )
