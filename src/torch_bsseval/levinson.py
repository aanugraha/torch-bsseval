"""The inverse of a block-Toeplitz matrix from the block Levinson recursion."""

import contextlib
import threading

import torch

SINGLE_STEPS = 16  # up to this number of steps, the recursion does not use FFTs
CPU_BATCH = 8  # up to this number of matrices, these steps are faster on a CPU than on a GPU


def levinson_inverses(matrices):
    """The inverses of block-Toeplitz matrices, without building these matrices.

    The matrices must be scaled, so that their diagonal elements are between 0.5 and 2.

    The first set of matrices has the shape (B, K, K, 2L - 1).  Each other set has the shape
    (B * n, k, k, 2L - 1), with n = K / k.  It is arranged as B block-diagonal matrices, so that one
    recursion is sufficient for all sets.

    The block Levinson recursion (Whittle, Wiggins and Robinson) gives the forward and backward
    prediction filters a and p.  Their normalized forms f and q are the first and the last block column
    of the inverse.  In the Gohberg-Semencul formula, the inverse consists of products of triangular
    block-Toeplitz matrices, which contain f and q and are applied with FFTs.

    Returns for each set a function that applies the inverses to (B, L, k, M), and a mask of the
    matrices for which the recursion succeeded.
    """
    B, K, _, width = matrices[0].shape
    joined = []
    for c in matrices:
        k = c.shape[1]
        blocks = c.new_zeros(B, K, K, width)
        for j, block in enumerate(c.split(B)):
            blocks[:, j * k : (j + 1) * k, j * k : (j + 1) * k] = block
        joined.append(blocks)
    *filters, valid = _prediction_filters(torch.cat(joined))
    out = []
    for i, c in enumerate(matrices):
        k, items = c.shape[1], slice(i * B, (i + 1) * B)
        own = [_diagonal_blocks(x[..., items, :, :], k) for x in filters]
        own_valid = valid[items].repeat(K // k)
        if k < K and not bool(own_valid.all()):  # one block that fails also affects the others
            *own, own_valid = _prediction_filters(c)
        out.append((_gohberg_semencul(*own), own_valid))
    return out


def _diagonal_blocks(x, k):
    """The n diagonal blocks of the matrices x: (..., B, n * k, n * k) -> (..., B * n, k, k)."""
    return torch.cat([x[..., j : j + k, j : j + k] for j in range(0, x.shape[-1], k)], dim=-3)


def _prediction_filters(c):
    """The block Levinson recursion.

    Returns the prediction filters a and p (L, B, k, k), their error covariances, and a mask of the
    matrices for which the recursion succeeded.  Each step of the recursion multiplies [a, z p] by a
    matrix polynomial of degree one.  The steps are divided into two halves (divide-and-conquer form of
    the Schur algorithm).  The matrix polynomial of the first half updates the residuals for the second
    half, and the polynomials of the two halves are multiplied with FFTs.
    """
    B, k, _, width = c.shape
    L = (width + 1) // 2
    lags = c[..., L - 1 :].permute(3, 0, 1, 2)  # R(t)[k, l] = c[k, l, t], t = 0 .. L - 1
    # the residuals for a = p = I at the lags 1 .. L; the step for lag L is not necessary and only shifts p
    residuals = torch.cat([torch.cat([lags[1:], torch.zeros_like(lags[:1])]), lags], dim=-1)
    few = B <= CPU_BATCH
    small = torch.device("cpu") if few else c.device
    # error covariances of the backward and of the forward prediction
    v = torch.stack([lags[0], lags[0]]).to(small)
    failed = torch.zeros(2, B, dtype=torch.int32, device=small)
    done = 0

    def polynomial(residuals):  # (m, B, k, 2 k) -> (m + 1, B, 2 k, 2 k)
        m = len(residuals)
        if m <= SINGLE_STEPS:
            with _ONE_CPU_THREAD if few else contextlib.nullcontext():
                return steps(residuals)
        half, N = m // 2, 1 << (m - 1).bit_length()
        first = polynomial(residuals[:half])
        spectrum = torch.fft.rfft(first, n=N, dim=0)
        later = torch.fft.irfft(torch.fft.rfft(residuals, n=N, dim=0) @ spectrum, n=N, dim=0)[half:m]
        second = polynomial(later)
        product = torch.fft.irfft(spectrum @ torch.fft.rfft(second, n=N, dim=0), n=N, dim=0)[:m]
        last = first[-1] @ second[-1]
        if N == m:  # circular convolution adds the last coefficient to the first one
            product[0] -= last
        return torch.cat([product, last[None]])

    def steps(residuals):
        nonlocal v, failed, done
        m, size = len(residuals), 2 * k  # rows of a coefficient
        x, y = residuals.to(small).transpose(0, 1).reshape(B, m * k, 2 * k).split(k, dim=2)
        one = torch.eye(size, dtype=c.dtype, device=small)
        # the two block columns of the polynomial; the second one is stored at the end of its buffer, so
        # that no shift is necessary
        a, p = one.new_zeros(B, (m + 1) * size, k), one.new_zeros(B, (2 * m + 1) * size, k)
        a[:, :size], p[:, m * size : (m + 1) * size] = one[:, :k], one[:, k:]
        for n in range(size, (m + 1) * size, size):
            done += 1
            if done == L:
                break
            delta = torch.stack([x[:, :k], x[:, :k].mT])
            factor, info = torch.linalg.cholesky_ex(v)
            failed += info.abs()
            gain = torch.cholesky_solve(delta, factor)  # reflection coefficients
            v = v - (delta.mT @ gain).flip(0)
            x_new = torch.baddbmm(x[:, k:], y[:, k:], gain[0], alpha=-1)
            y = torch.baddbmm(y[:, :-k], x[:, :-k], gain[1], alpha=-1)
            x = x_new
            a_n, p_n = a[:, :n], p[:, (m + 1) * size - n :][:, :n]
            a_new = torch.baddbmm(a_n, p_n, gain[0], alpha=-1)
            p_n.baddbmm_(a_n, gain[1], alpha=-1)
            a[:, :n] = a_new
        out = torch.cat([a, p[:, : (m + 1) * size]], dim=2)
        return out.reshape(B, m + 1, size, size).transpose(0, 1).to(c.device)

    product = polynomial(residuals)  # applied to [I, z I]
    a, p = product[:L, :, :k, :k].clone(), product[1:, :, k:, k:].clone()
    a[1:] += product[: L - 1, :, k:, :k]
    p[: L - 1] += product[2:, :, :k, k:]
    factor, info = torch.linalg.cholesky_ex(v)
    # the matrix is singular to working precision if an error covariance is as small as the rounding errors
    pivots = factor.diagonal(dim1=2, dim2=3).square().amin(dim=2)
    valid = (failed + info.abs() == 0) & (pivots > k * L * torch.finfo(c.dtype).eps)
    valid = valid.all(dim=0).to(c.device)
    v_p, v_a = torch.where(valid[:, None, None], v.to(c.device), torch.eye(k, dtype=c.dtype, device=c.device))
    return a, p, v_a, v_p, valid


class _OneCPUThread:
    """Context manager for computations on one CPU thread, which is faster for small matrices.

    The number of threads is a setting of the process.  Thus, if several Python threads use this context
    at the same time, the first one saves the number and each one restores it.
    """

    def __init__(self):
        self.lock, self.users, self.threads = threading.Lock(), 0, None

    def __enter__(self):
        with self.lock:
            threads = torch.get_num_threads()
            if not self.users or threads != 1:  # a number above one was set by the caller
                self.threads = threads
            torch.set_num_threads(1)
            self.users += 1

    def __exit__(self, *_):
        with self.lock:
            torch.set_num_threads(self.threads)
            self.users -= 1


_ONE_CPU_THREAD = _OneCPUThread()


def _gohberg_semencul(a, p, v_a, v_p):
    """A function that applies the inverse of a block-Toeplitz matrix to (B, L, k, M)."""
    L, B, k, _ = a.shape
    f = a.transpose(0, 1) @ torch.cholesky_inverse(torch.linalg.cholesky_ex(v_a)[0])[:, None]
    q = p.transpose(0, 1) @ torch.cholesky_inverse(torch.linalg.cholesky_ex(v_p)[0])[:, None]
    N = 1 << (2 * L - 2).bit_length()
    # the inverses of f[0] and q[L - 1] are v_a and v_p; the formula needs q shifted by one block
    q = torch.cat([torch.zeros_like(q[:, :1]), q[:, :-1]], dim=1)
    columns = torch.fft.rfft(torch.cat([f, q], dim=-1), n=N, dim=1)  # (B, F, k, 2 k)
    middle = torch.zeros(B, 1, 2 * k, 2 * k, dtype=a.dtype, device=a.device)
    middle[:, 0, :k, :k] = v_a
    middle[:, 0, k:, k:] = -v_p

    def inverse(y):
        z = torch.fft.irfft(columns.mH @ torch.fft.rfft(y, n=N, dim=1), n=N, dim=1)[:, :L]
        return torch.fft.irfft(columns @ torch.fft.rfft(middle @ z, n=N, dim=1), n=N, dim=1)[:, :L]

    return inverse
