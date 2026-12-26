"""The normal equations of the distortion filters: a symmetric block-Toeplitz system, solved in float64."""

import functools
import warnings

import torch

from .cholesky import cholesky_inverse
from .levinson import levinson_inverses

#: Solvers of the normal equations, see ``torch_bsseval.score``.
SOLVERS = ("auto", "levinson", "cholesky")

#: "auto" selects the Cholesky factorization up to this number of equations in all matrices together.
CHOLESKY_SIZE = 2048

#: Approximate limit in bytes for the Cholesky factors that are computed in one batch.
MAX_FACTOR_BYTES = 2**31

#: Largest number of steps of the iterative refinement, as in LAPACK.
REFINEMENT_STEPS = 30


def check_options(filter_length, solver):
    if filter_length < 1:
        raise ValueError("the filter length must be at least 1")
    if solver not in SOLVERS:
        raise ValueError(f"solver must be one of {', '.join(map(repr, SOLVERS))}")


def prepare(matrices, solver):
    """Prepare the solution of the normal equations G x = d for several sets of matrices G, in float64.

    The equations are sum_l sum_b c[k, l, a - b] x[b, l] = d[a, k].  Each set of matrices is given by
    c (B, k, k, 2L - 1) with c[l, k, -t] = c[k, l, t].  Returns for each set a function d -> x, with d and x
    of the shape (B, L, k, M).  The solutions are differentiated implicitly, so that a backward pass
    needs one more solve.
    """
    with torch.no_grad():
        scaled = [_scaled(c) for c in matrices]
        if solver == "auto":
            solver = _fastest_solver(matrices[0])
        inverses = levinson_inverses([x[0] for x in scaled]) if solver == "levinson" else [None] * len(scaled)
        return [_solver(c, *x, inverse) for c, x, inverse in zip(matrices, scaled, inverses)]


def _scaled(c):
    """Scale the matrices to diagonal elements between 0.5 and 2.

    Returns the scaled matrices, the scale, and a mask of the matrices in which all elements are finite.
    The other matrices are replaced by the identity.
    """
    L = (c.shape[-1] + 1) // 2
    usable = c.isfinite().flatten(1).all(dim=1)[:, None, None, None]
    if not bool(usable.all()):
        identity = torch.zeros_like(c)
        identity[..., L - 1].diagonal(dim1=1, dim2=2).fill_(1.0)
        c = torch.where(usable, c, identity)
    # the scale is a power of two, so that the scaling has no rounding error
    scale = (-0.5 * c[..., L - 1].diagonal(dim1=1, dim2=2).log2()).round().exp2()
    scale = scale[:, None, :, None]
    return c * scale.transpose(1, 2) * scale, scale, usable


def _solver(c, scaled, scale, usable, levinson):
    """The function d -> x for one set of matrices."""
    refined_solve = _refined_solver(scaled, scale, levinson)

    def solution(y):  # a right-hand side that is not finite gives NaN and does not affect the others
        finite = usable & y.isfinite().all(dim=2, keepdim=True).all(dim=1, keepdim=True)
        x = scale * refined_solve(torch.where(finite, scale * y, 0.0))
        return torch.where(finite, x, float("nan"))

    return lambda d: _Solve.apply(c, d, solution)


def _fastest_solver(c):
    """The solver that "auto" selects, from the number of equations in all B matrices."""
    B, k, _, width = c.shape
    return "levinson" if B * k * (width + 1) // 2 > CHOLESKY_SIZE else "cholesky"


class _Solve(torch.autograd.Function):
    """The solution x of the normal equations G x = d, where c contains the elements of G.

    G x = d gives dx = G^-1 (dd - dG x).  G is symmetric.  Thus, for the gradient y of x, the gradient of d
    is w = G^-1 y, and the gradient of G is -w x^T.
    """

    @staticmethod
    def forward(ctx, c, d, solution):
        x = solution(d)
        ctx.solution = solution
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(c, x)
        return x

    @staticmethod
    def backward(ctx, y):
        c, x = ctx.saved_tensors or (None, None)
        w = _Solve.apply(c, y, ctx.solution)
        return None if x is None else -_sums_of_diagonals(w, x), w, None


def _sums_of_diagonals(w, x):
    """The gradient of <w, G x> for c: sum_b sum_m w[b + t, k, m] x[b, l, m] for each lag t, by FFT."""
    L = x.shape[1]
    N = 1 << (2 * L - 2).bit_length()
    W, X = (torch.fft.rfft(v, n=N, dim=1) for v in (w, x))  # (B, F, k, M)
    sums = torch.fft.irfft(W @ X.mH, n=N, dim=1).permute(0, 2, 3, 1)
    return torch.cat([sums[..., N - L + 1 :], sums[..., :L]], dim=-1)


def _toeplitz(c):
    """The product of the matrix of the normal equations with x (B, L, k, M), by FFT."""
    L = (c.shape[-1] + 1) // 2
    N = 1 << max(3 * L - 3, 0).bit_length()
    kernel = torch.cat(
        [c[..., L - 1 :], c.new_zeros(c.shape[:-1] + (N - 2 * L + 1,)), c[..., : L - 1]], dim=-1
    )
    spectrum = torch.fft.rfft(kernel).permute(0, 3, 1, 2)  # (B, F, k, k)
    return lambda x: torch.fft.irfft(spectrum @ torch.fft.rfft(x, n=N, dim=1), n=N, dim=1)[:, :L]


def _refined_solver(c, scale, levinson):
    """The function that solves the normal equations with an approximate inverse and iterative refinement.

    If the inverses ``levinson`` are given, they are used first.  The matrices for which the refinement does
    not converge are factorized with the Cholesky method.  There is a warning if a matrix is singular to
    working precision, if its factorization needs a shift, or if the refinement does not converge.
    """
    B, k, _, width = c.shape
    size = max(1, int(MAX_FACTOR_BYTES // (24 * (k * (width + 1) // 2) ** 2)))  # to use less memory
    norm = _norm(c)

    def complete(items, inverse, valid, shifted):
        s = scale[items]
        matrix = c[items] / (s * s.transpose(1, 2))  # without the scaling
        condition = _reciprocal_condition(matrix, lambda y: s * inverse(s * y))
        singular = shifted | (condition < torch.finfo(c.dtype).eps)
        return inverse, valid, singular, _toeplitz(c[items]), norm[items]

    @functools.lru_cache(maxsize=2 if B <= size else 0)  # the factors can be used again
    def factorized(items):
        items = list(items)
        return complete(items, *_shifted_cholesky_inverse(c[items]))

    if levinson:
        levinson = complete(slice(None), *levinson, False)

    def refined_solve(y):
        x, warn = torch.zeros_like(y), torch.zeros(B, dtype=torch.bool, device=y.device)

        def attempt(items, inverse, valid, singular, product, norm):
            """Solve for the matrices ``items``.  Returns those for which it did not succeed."""
            solution, converged = _refine(inverse, product, norm, y[items])
            x[items] = torch.where(valid[:, None, None, None], solution, float("nan"))
            warn[items] = singular | ~(valid & converged)
            return items[~(valid & converged)]

        remaining = torch.arange(B, device=y.device)
        if levinson:
            remaining = attempt(remaining, *levinson)
        if len(remaining):
            for part in remaining.split(size):
                attempt(part, *factorized(tuple(part.tolist())))
        if bool(warn.any()):
            warnings.warn(
                "torch_bsseval: the matrix for the distortion filters is nearly singular, because reference "
                "channels are linearly dependent, or nearly so, or have very different levels. The metrics "
                "that need these filters can have errors.",
                stacklevel=2,
            )
        return x

    return refined_solve


def _refine(inverse, product, norm, y):
    """Solve G x = y by iterative refinement, where ``inverse`` applies an approximate inverse of G.

    Returns the solution and a mask of the matrices for which it converged for all right-hand sides.  The
    test for convergence is similar to that of LAPACK (dsposv): |y - G x| <= sqrt(n) eps |G| |x| in the
    infinity norm.
    """
    limit = norm[:, None] * (y.shape[1] * y.shape[2]) ** 0.5 * torch.finfo(y.dtype).eps

    def size(v):
        return v.abs().amax(dim=(1, 2))  # (B, M)

    x, r = torch.zeros_like(y), y
    best, smallest = torch.full_like(y, float("nan")), torch.full_like(size(y), float("inf"))
    for _ in range(REFINEMENT_STEPS + 1):
        x = x + inverse(r)
        r = y - product(x)
        error = size(r) / (limit * size(x))
        error = torch.where(size(r) == 0, 0.0, error)
        best = torch.where((error < smallest)[:, None, None], x, best)
        smallest = smallest.fmin(error)
        if bool((smallest <= 1).all()):
            break
    return best, (smallest <= 1).all(dim=1)


def _norm(c):
    """The 1-norm of the matrices, which is equal to the infinity norm, because they are symmetric."""
    L = (c.shape[-1] + 1) // 2
    return c.abs().sum(dim=1).unfold(-1, L, 1).sum(dim=-1).flatten(1).amax(dim=1)


def _reciprocal_condition(c, inverse):
    """An estimate of the reciprocal condition number of the matrices in the 1-norm.

    MATLAB gives a warning if this number is less than eps.  As in LAPACK, the norm of the inverse is
    estimated from a few products with the inverse (method of Hager and Higham).
    """
    B, k, _, width = c.shape
    L = (width + 1) // 2
    n = L * k
    # the iteration below can fail for special matrices; LAPACK also uses this vector with alternating signs
    signs = 1.0 - 2.0 * (torch.arange(n, device=c.device) % 2)
    x = signs * torch.linspace(1, 2, n, dtype=c.dtype, device=c.device) / (1.5 * n)
    alternating = inverse(x.view(1, L, k, 1).repeat(B, 1, 1, 1)).abs().sum(dim=(1, 2, 3))
    x = c.new_full((B, L, k, 1), 1 / n)
    largest = c.new_zeros(B)
    for _ in range(5):
        y = inverse(x)
        size = y.abs().sum(dim=(1, 2, 3))
        if not bool((size > largest).any()):
            break
        largest = largest.maximum(size)
        slope = inverse(torch.where(y < 0, -1.0, 1.0).to(c.dtype)).abs().flatten(1)
        x = torch.zeros_like(slope).scatter_(1, slope.argmax(dim=1, keepdim=True), 1.0).view_as(x)
    return 1 / (_norm(c) * largest.maximum(alternating))


def _shifted_cholesky_inverse(c):
    """The approximate inverses from Cholesky factorizations, a mask of those that succeeded, and a mask
    of those that needed a shift.

    If the factorization of a matrix fails, a multiple of the identity is added to the matrix.  The
    multiples are eps, 10 eps, 100 eps, ... times its largest diagonal element, until the factorization
    succeeds.
    """
    unit = torch.finfo(c.dtype).eps * c[..., c.shape[-1] // 2].diagonal(dim1=1, dim2=2).amax(dim=1)
    shift = torch.zeros_like(unit)
    for exponent in range(12):
        inverse, valid = cholesky_inverse(c, shift)
        if bool(valid.all()):
            break
        shift = torch.where(valid, shift, 10.0**exponent * unit)
    return inverse, valid, shift > 0
