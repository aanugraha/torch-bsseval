"""The inverse of a block-Toeplitz matrix from its Cholesky factor."""

import torch

SUBSTITUTION_BLOCK = 2048  # block size of the triangular solves on a GPU


def cholesky_inverse(c, shift=None):
    """The inverse of the matrix of the normal equations from its Cholesky factor.

    If ``shift`` is given, it is added to the diagonal of the matrix before the factorization.
    Returns a function that applies the inverse to (B, L, k, M), and a mask of the matrices that are
    positive definite.  If no matrix is positive definite, None replaces the function.
    """
    B, k = c.shape[:2]
    L = (c.shape[-1] + 1) // 2
    n = k * L
    G = c.unfold(-1, L, 1).flip(-1).permute(0, 1, 3, 2, 4).reshape(B, n, n)  # G[k, a, l, b] = c[k, l, a - b]
    if shift is not None:
        G.diagonal(dim1=1, dim2=2).add_(shift[:, None])
    block = SUBSTITUTION_BLOCK if c.device.type == "cuda" else 0
    if B > 1 and block and n >= block:  # on a GPU, large matrices are factorized faster one at a time
        factors = [torch.linalg.cholesky_ex(G[i]) for i in range(B)]
        factor, info = torch.stack([f[0] for f in factors]), torch.stack([f[1] for f in factors])
        del factors
    else:
        factor, info = torch.linalg.cholesky_ex(G)
    del G
    valid = info == 0
    if not bool(valid.any()):
        return None, valid
    if not bool(valid.all()):
        factor = torch.where(valid[:, None, None], factor, torch.eye(n, dtype=c.dtype, device=c.device))
    solve = _factor_solve(factor, block)

    def inverse(y):
        x = solve(y.transpose(1, 2).reshape(B, n, -1))
        return x.reshape(B, k, L, -1).transpose(1, 2)

    return inverse, valid


def _factor_solve(factor, block):
    """A function that solves with a Cholesky factor, by the fastest method for the device and the size."""
    if not block:  # on a CPU, cholesky_solve copies the factor in each call
        solve = torch.linalg.solve_triangular
        return lambda y: solve(factor.mT, solve(factor, y, upper=False), upper=True)
    if factor.shape[-1] > block:
        return _substitution(factor, block)
    return lambda y: torch.cholesky_solve(y, factor)


def _substitution(factor, block):
    """Blocked forward and backward substitution with a Cholesky factor, by matrix products.

    On a GPU, this is several times faster than the triangular solves of PyTorch.
    """
    B, n, _ = factor.shape
    spans = [(i, min(i + block, n)) for i in range(0, n, block)]
    # the diagonal blocks are inverted in one batch, and the last block is extended with the identity
    size = 1 << (block - 1).bit_length()
    diagonal = torch.eye(size, dtype=factor.dtype, device=factor.device).repeat(B, len(spans), 1, 1)
    for i, (a, b) in enumerate(spans):
        diagonal[:, i, : b - a, : b - a] = factor[:, a:b, a:b]
    diagonal = _lower_inverse(diagonal)
    inverses = [diagonal[:, i, : b - a, : b - a] for i, (a, b) in enumerate(spans)]

    def substitute(z):
        z = z.clone()
        for (a, b), inv in zip(spans, inverses):
            if a:
                z[:, a:b] -= factor[:, a:b, :a] @ z[:, :a]
            z[:, a:b] = inv @ z[:, a:b]
        for (a, b), inv in zip(reversed(spans), reversed(inverses)):
            if b < n:
                z[:, a:b] -= factor[:, b:, a:b].mT @ z[:, b:]
            z[:, a:b] = inv.mT @ z[:, a:b]
        return z

    return substitute


def _lower_inverse(T):
    """Inverses of lower triangular matrices (..., P, P) by matrix products.  P is a power of two.

    The recursion is inv([[A, 0], [C, D]]) = [[inv(A), 0], [-inv(D) C inv(A), inv(D)]].  A and D of all
    matrices are inverted in one batch.
    """
    P = T.shape[-1]
    if P == 1:
        return 1.0 / T
    h = P // 2
    halves = _lower_inverse(torch.stack([T[..., :h, :h], T[..., h:, h:]]))
    out = torch.zeros_like(T)
    out[..., :h, :h] = halves[0]
    out[..., h:, h:] = halves[1]
    out[..., h:, :h] = -(halves[1] @ T[..., h:, :h] @ halves[0])
    return out
