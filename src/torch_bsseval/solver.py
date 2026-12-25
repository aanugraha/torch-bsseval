"""The normal equations of the distortion filters: a symmetric block-Toeplitz system, solved in float64."""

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


def check_options(filter_length, solver):
    if filter_length < 1:
        raise ValueError("the filter length must be at least 1")
    if solver not in SOLVERS:
        raise ValueError(f"solver must be one of {', '.join(map(repr, SOLVERS))}")


def solve(systems, solver):
    """Solve sum_l sum_b c[k, l, a - b] x[b, l] = d[a, k], the normal equations, in float64.

    ``systems`` is a list of pairs (c, d), and the result is the list of the solutions x.
    c: (B, k, k, 2L - 1) with c[l, k, -t] = c[k, l, t], d and x: (B, L, k, M).  If gradients are enabled,
    the solutions are differentiated implicitly, so that a backward pass needs one more solve.
    """
    with torch.no_grad():
        scaled = [_scaled(c.detach()) for c, _ in systems]
        matrices = [g for g, _, _ in scaled]
        if solver == "auto":
            solver = _fastest_solver(matrices[0])
        inverses = levinson_inverses(matrices) if solver == "levinson" else [None] * len(systems)
    return [_solution(c, d, *x, solver, inverse) for (c, d), x, inverse in zip(systems, scaled, inverses)]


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


def _solution(c, d, scaled, scale, usable, solver, inverse):
    with torch.no_grad():
        refined_solve = _refined_solver(scaled, solver, inverse)

        def solution(y):  # a right-hand side that is not finite gives NaN and does not affect the others
            finite = usable & y.isfinite().all(dim=2, keepdim=True).all(dim=1, keepdim=True)
            x = scale * refined_solve(torch.where(finite, scale * y, 0.0))
            return torch.where(finite, x, float("nan"))

        x = solution(d.detach())
    if torch.is_grad_enabled() and (c.requires_grad or d.requires_grad):
        # G x = d gives dx = G^-1 (dd - dG x).  The residual G x - d is computed from the tensors in the
        # graph.  Its value is zero within rounding errors, and its differential is dG x - dd.
        x = x - _ImplicitSolve.apply(_toeplitz(c)(x) - d, solution)
    return x


def _fastest_solver(c):
    """The solver that "auto" selects, from the number of equations in all B matrices."""
    B, k, _, width = c.shape
    return "levinson" if B * k * (width + 1) // 2 > CHOLESKY_SIZE else "cholesky"


class _ImplicitSolve(torch.autograd.Function):
    """z -> G^-1 z for the symmetric matrix G of the normal equations.

    The forward pass returns zero, because z is a residual that is zero within rounding errors.
    """

    @staticmethod
    def forward(ctx, z, solution):
        ctx.solution = solution
        return torch.zeros_like(z)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        return ctx.solution(grad), None


def _toeplitz(c):
    """The product of the matrix of the normal equations with x (B, L, k, M), by FFT."""
    L = (c.shape[-1] + 1) // 2
    N = 1 << max(3 * L - 3, 0).bit_length()
    kernel = torch.cat(
        [c[..., L - 1 :], c.new_zeros(c.shape[:-1] + (N - 2 * L + 1,)), c[..., : L - 1]], dim=-1
    )
    kernel = torch.fft.rfft(kernel).permute(0, 3, 1, 2)  # (B, F, k, k)
    return lambda x: torch.fft.irfft(kernel @ torch.fft.rfft(x, n=N, dim=1), n=N, dim=1)[:, :L]


def _refined_solver(c, solver, inverse=None):
    """The function that solves the normal equations for a right-hand side (B, L, k, M).

    Iterative refinement with an approximate inverse continues until the solution has the accuracy of
    float64.  If it does not converge with the inverse of the Levinson recursion, the system is solved
    with a Cholesky factorization.  If the matrix is singular to working precision, a small multiple of
    the identity is added before the factorization.  The normal equations themselves do not change.
    """
    product = _toeplitz(c)
    norm = c.abs().sum(dim=(2, 3)).amax(dim=1)  # upper bound of the infinity norm of the matrix
    if solver == "cholesky":
        size = max(1, int(MAX_FACTOR_BYTES // (24 * (c.shape[1] * (c.shape[-1] + 1) // 2) ** 2)))
        if len(c) > size:  # one part at a time, to use less memory
            parts = c.split(size)
            return lambda d: torch.cat([_refined_solver(x, solver)(y) for x, y in zip(parts, d.split(size))])
        inverse = cholesky_inverse(c)
    inverse, valid = inverse or levinson_inverses([c])[0]

    def solve(d):
        if bool(valid.any()):
            x, converged = _refine(inverse, product, norm, d)
        else:
            x, converged = torch.zeros_like(d), valid
        failed = torch.nonzero(~(valid & converged))[:, 0]
        if not len(failed):
            return x
        again = _shifted_solve if solver == "cholesky" else lambda c, d: _refined_solver(c, "cholesky")(d)
        return x.index_copy(0, failed, again(c[failed], d[failed]))

    return solve


def _refine(inverse, product, norm, y, max_steps=100, slowest=0.7):
    """Iterative refinement for the right-hand side y (B, L, k, M).

    Returns the solution and a mask (B,) of the matrices for which it converged.  The refinement stops
    when a step is larger than ``slowest`` times the previous step.  If the approximate inverse is
    inaccurate, the steps can be zero at a wrong solution.  Thus the residual is checked at the end.
    """
    x = inverse(y)
    converged = torch.zeros(len(y), dtype=torch.bool, device=y.device)
    active = ~converged
    last = None
    for _ in range(max_steps):
        dx = inverse(y - product(x))
        x = torch.where(active[:, None, None, None], x + dx, x)
        step = (dx.abs().amax(dim=(1, 2)) / x.abs().amax(dim=(1, 2)).clamp_min(1e-300)).amax(dim=1)
        rate = step if last is None else step / last  # the remaining error is approximately step * rate
        done = step.isfinite() & (step * rate.clamp(max=1.0) <= 1e-15)
        # no more progress: the accuracy of float64 is reached, or the refinement does not converge
        stalled = ~(rate <= slowest) if last is not None else step.isnan()
        converged |= active & (
            done | (stalled & step.isfinite() & (last <= 1e-7) if last is not None else done)
        )
        active &= ~(done | stalled)
        if not bool(active.any()):
            break
        last = step.clamp_min(1e-300)
    residual, size_x, size_y = (z.abs().amax(dim=(1, 2)) for z in (y - product(x), x, y))
    return x, converged & (residual <= 1e-10 * (norm[:, None] * size_x + size_y)).all(dim=1)


def _shifted_solve(c, d, steps=2):
    """Solve the normal equations for matrices that are singular, or nearly singular, to working precision.

    A multiple of the identity is added to the matrix before the Cholesky factorization.  The factor is
    eps, 10 eps, 100 eps, ... times the largest diagonal element.  The first value is used for which the
    factorization succeeds and the refinement steps do not increase.  The refinement uses the original
    normal equations.
    """
    product = _toeplitz(c)
    unit = torch.finfo(c.dtype).eps * c.diagonal(dim1=1, dim2=2).amax(dim=(1, 2))

    def solve(y):
        x = inverse(y)
        sizes = []
        for _ in range(steps):
            dx = inverse(y - product(x))
            x = x + dx
            sizes.append(dx.square().sum(dim=(1, 2, 3)))
        return x, sizes

    warnings.warn(
        "torch_bsseval: the reference channels are linearly dependent, or nearly so, within the filter "
        "length. The metrics that need the distortion filters can then depend on rounding errors.",
        stacklevel=2,
    )
    shift = unit
    for _ in range(12):
        x = torch.full_like(d, float("nan"))  # remains NaN if no factorization succeeds
        inverse, accepted = cholesky_inverse(c, shift)
        if bool(accepted.any()):
            solution, sizes = solve(d)
            x = torch.where(accepted[:, None, None, None], solution, x)
            accepted = accepted & (sizes[-1] <= sizes[0])
        if bool(accepted.all()):
            break
        shift = torch.where(accepted, shift, 10 * shift)
    return x
