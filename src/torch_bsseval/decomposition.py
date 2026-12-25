"""The BSS Eval decomposition: correlations, distortion filters and energy ratios, computed with FFTs."""

import torch

from .solver import solve

#: Approximate limit in bytes for the largest arrays of a batch of frames or signal segments.  Use a
#: smaller value if the GPU runs out of memory.
MAX_BATCH_BYTES = 2**31


def block_length(L):
    """FFT length for the signals: the smallest power of two that is at least 1024 and at least ``8 * L``."""
    return max(1024, 1 << (8 * L - 1).bit_length())


def batch_size(K, Ke, length, L, filters):
    """Number of frames in a batch."""
    return max(
        1, int(MAX_BATCH_BYTES // (8 * (8 * (K + Ke) * (length + block_length(L)) + 48 * filters * K**2 * L)))
    )


def _segments(x, start, stop, size, hop):
    """Segments of ``size`` samples, every ``hop`` samples, of x (..., T) from start to stop, zero-padded."""
    T = x.shape[-1]
    x = x[..., max(start, 0) : max(min(stop, T), 0)]
    before = max(-start, 0)
    return torch.nn.functional.pad(x, (before, stop - start - before - x.shape[-1])).unfold(-1, size, hop)


def _parts(n_smp, hop, bytes_per_segment, device):
    """Ranges of segments that are processed in one batch.  On a CPU, smaller batches are faster."""
    total = -(-n_smp // hop)
    step = max(
        1, int(min(MAX_BATCH_BYTES, 2**28 if device.type == "cpu" else MAX_BATCH_BYTES) // bytes_per_segment)
    )
    return [(i, min(i + step, total)) for i in range(0, total, step)]


def _correlations(r, e, L):
    """Correlations of the reference channels with each other and with the estimates.

    r: (B, K, T), e: (B, Ke, T).  Returns c (B, K, K, 2L - 1) and d (B, L, K, Ke):

        c[k, l, t + L - 1] = sum_n r_k[n] r_l[n + t]
        d[a, k, m] = sum_n r_k[n] e_m[n + a]

    c is exactly symmetric: the value for (l, k, -t) is equal to the value for (k, l, t).
    """
    B, K, T = r.shape
    # Each segment of the references is correlated with the signals from L - 1 samples before it to
    # L - 1 samples after it.  The products are summed over the segments in the frequency domain.
    N = block_length(L)
    hop = N - 2 * (L - 1)
    y = torch.cat([r, e], dim=1)
    spectrum = 0.0
    for i, stop in _parts(T, hop, 32 * B * (2 * K + e.shape[1]) * N, r.device):
        around = _segments(
            y, i * hop - (L - 1), (stop - 1) * hop + N - (L - 1), N, hop
        )  # (B, K + Ke, segments, N)
        inside = torch.nn.functional.pad(around[:, :K, :, L - 1 : L - 1 + hop], (L - 1, L - 1))
        V = torch.fft.rfft(around).permute(0, 3, 2, 1)  # (B, F, segments, K + Ke)
        U = torch.fft.rfft(inside).permute(0, 3, 2, 1)
        spectrum = spectrum + U.mH @ V  # (B, F, K, K + Ke)
    c = torch.fft.irfft(spectrum.permute(0, 2, 3, 1), n=N)  # (B, K, K + Ke, N)
    d = c[:, :, K:, :L].permute(0, 3, 1, 2)
    c = torch.cat([c[:, :, :K, N - L + 1 :], c[:, :, :K, :L]], dim=-1)
    # as in the MATLAB code, the blocks above the diagonal are the transposed blocks below it
    lower = torch.ones(K, K, dtype=torch.bool, device=r.device).tril()
    c = torch.where(lower[..., None], c, c.transpose(1, 2).flip(-1))
    k = torch.arange(K, device=r.device)
    c[:, k, k, : L - 1] = c[:, k, k, L:].flip(-1)
    return c, d


def distortion_filters(r, e, L, targets, solver, loading):
    """Spectra of the least-squares distortion filters.

    r: (B, S, C, T) references of B frames, e: (B, Se, C, T) estimates.  Returns two results:

    - (B, F, Se * C, S * C): the filters that project all estimates on all reference channels
    - for each reference j, (B, F, n * C, C): the filters that project the n estimates ``targets[j]``
      on this reference only
    """
    B, S, C, T = r.shape
    c, d = _correlations(r.reshape(B, S * C, T), e.reshape(B, -1, T), L)
    k = torch.arange(S * C, device=r.device)
    power = c[:, k, k, L - 1]
    # A zero channel gives zero rows in the matrix.  With a one on the diagonal, its filters are zero.
    # This is the minimum-norm least-squares solution.
    diagonal = torch.zeros_like(c)
    diagonal[:, k, k, L - 1] = loading + (power + loading == 0).to(c.dtype)
    c = c + diagonal

    def spectra(w):
        return torch.fft.rfft(w, n=block_length(L), dim=1).transpose(2, 3)

    systems = [(c, d)]
    if S > 1:
        own = [slice(j * C, (j + 1) * C) for j in range(S)]
        columns = [[m * C + i for m in targets[j] for i in range(C)] for j in range(S)]
        systems.append(
            (
                torch.cat([c[:, x, x] for x in own]),
                torch.cat([d[:, :, x][..., y] for x, y in zip(own, columns)]),
            )
        )
    every, *w = [spectra(x) for x in solve(systems, solver)]
    # with one source, the two projections are identical, so that the SIR is exactly infinite
    return every, list(w[0].chunk(S)) if w else [every]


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
        y = torch.fft.irfft((w @ X).permute(0, 2, 3, 1), n=N)[..., L - 1 :]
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
