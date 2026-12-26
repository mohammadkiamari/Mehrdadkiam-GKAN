"""KAN layer with learnable B-spline edge functions (paper, Appendix A)."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def uniform_grid(low: Tensor, high: Tensor, grid_size: int, degree: int) -> Tensor:
    """Uniform knots over [low, high] per input, extended by `degree` knots on each side.

    `low` and `high` have shape (in,); the result has shape (in, grid_size + 2 * degree + 1).
    """
    step = (high - low) / grid_size
    offsets = torch.arange(-degree, grid_size + degree + 1, dtype=low.dtype, device=low.device)
    return low[:, None] + step[:, None] * offsets


def bspline_basis(x: Tensor, knots: Tensor, degree: int) -> Tensor:
    """Evaluate all B-spline bases by the Cox-de Boor recursion.

    `x` is (N, in) and `knots` is (in, grid_size + 2 * degree + 1).
    Returns (N, in, grid_size + degree). Bases are zero outside the extended knots.
    """
    x = x.unsqueeze(-1)
    basis = ((x >= knots[:, :-1]) & (x < knots[:, 1:])).to(x.dtype)
    for d in range(1, degree + 1):
        left = (x - knots[:, : -(d + 1)]) / (knots[:, d:-1] - knots[:, : -(d + 1)])
        right = (knots[:, d + 1 :] - x) / (knots[:, d + 1 :] - knots[:, 1:-d])
        basis = left * basis[..., :-1] + right * basis[..., 1:]
    return basis


class KANLayer(nn.Module):
    """Maps (N, in) to (N, out) with one learnable univariate function per edge.

    Each edge computes phi(x) = w_b * silu(x) + w_s * sum_i c_i B_i(x) (Eqs. 9-11), and each
    output sums its incoming edges (Eq. 2) plus a bias. There are g + k + 2 parameters per
    edge and one bias per output, which reproduces every parameter count in the paper.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        grid_size: int = 3,
        degree: int = 1,
        noise_scale: float = 0.1,
        grid_range: tuple[float, float] = (-1.0, 1.0),
    ):
        super().__init__()
        if grid_size < 1 or degree < 0:
            raise ValueError("grid_size must be >= 1 and degree must be >= 0")
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.degree = degree

        low = torch.full((in_features,), float(grid_range[0]))
        high = torch.full((in_features,), float(grid_range[1]))
        self.register_buffer("knots", uniform_grid(low, high, grid_size, degree))

        self.base_weight = nn.Parameter(torch.empty(out_features, in_features))
        self.spline_weight = nn.Parameter(torch.ones(out_features, in_features))
        self.coef = nn.Parameter(torch.empty(out_features, in_features, grid_size + degree))
        self.bias = nn.Parameter(torch.zeros(out_features))

        self._cache: tuple[Tensor, Tensor, Tensor] | None = None

        # w_s = 1, spline(x) ~ 0, and w_b from Xavier initialization.
        nn.init.xavier_uniform_(self.base_weight)
        nn.init.normal_(self.coef, std=noise_scale / grid_size)

    def _basis(self, x: Tensor) -> Tensor:
        """Evaluate the basis, reusing the last result while a fixed input repeats.

        In full-batch training the first layer sees the same input every epoch, and its basis
        would otherwise dominate the run time.
        """
        if x.requires_grad:
            return bspline_basis(x, self.knots, self.degree)
        if self._cache is not None:
            old_x, old_knots, basis = self._cache
            if (
                old_x.device == x.device
                and old_x.dtype == x.dtype
                and torch.equal(old_x, x)
                and torch.equal(old_knots, self.knots)
            ):
                return basis
        basis = bspline_basis(x, self.knots, self.degree)
        self._cache = (x.detach().clone(), self.knots.clone(), basis)
        return basis

    def forward(self, x: Tensor) -> Tensor:
        basis = self._basis(x)
        coef = self.spline_weight.unsqueeze(-1) * self.coef
        return F.linear(F.silu(x), self.base_weight, self.bias) + F.linear(
            basis.flatten(1), coef.flatten(1)
        )

    @torch.no_grad()
    def update_grid(self, x: Tensor, margin: float = 0.01, rcond: float = 1e-4) -> None:
        """Refit the knots to the range of `x`, keeping each spline as close as possible.

        Knots stay uniform. Quantile-based knots collapse here, because bag-of-words inputs
        are mostly zeros. New coefficients are the least-squares fit of the old curves at `x`;
        the pseudo-inverse handles inputs with fewer distinct values than bases, and `rcond`
        drops nearly unsupported directions, which would otherwise get huge coefficients.
        """
        low, high = x.min(dim=0).values, x.max(dim=0).values
        pad = margin * (high - low)
        # A constant input would give a zero-width grid, so give it unit width instead.
        pad = torch.where(high > low, pad, torch.full_like(pad, 0.5))
        new_knots = uniform_grid(low - pad, high + pad, self.grid_size, self.degree)

        points = x.double()
        old = bspline_basis(points, self.knots.double(), self.degree).transpose(0, 1)
        new = bspline_basis(points, new_knots.double(), self.degree).transpose(0, 1)
        curves = old @ self.coef.double().permute(1, 2, 0)  # (in, N, out)
        gram = new.transpose(1, 2) @ new
        fitted = torch.linalg.pinv(gram, rtol=rcond, hermitian=True) @ (
            new.transpose(1, 2) @ curves
        )

        self.coef.copy_(fitted.permute(2, 0, 1))
        self.knots.copy_(new_knots)

    def extra_repr(self) -> str:
        return (
            f"{self.in_features}, {self.out_features}, "
            f"grid_size={self.grid_size}, degree={self.degree}"
        )
