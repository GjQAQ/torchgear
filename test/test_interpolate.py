import pytest
import torch

from torchgear.interpolate import (
    NdBSpline,
    augknt,
    bspline_derivative,
    de_boor_batch,
    design_matrix,
    evaluate_all_bspl,
    find_span_batch,
    make_interp_spline_1d,
    not_a_knot,
    num_coeffs,
)


def _poly(x):
    return x**3 + 2 * x**2 + x + 1


def _poly_deriv(x):
    return 3 * x**2 + 4 * x + 1


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_from_grid_1d_interpolates_nodes(dtype):
    x = torch.linspace(0, 3, 10, dtype=dtype)
    y = _poly(x)
    spline = NdBSpline.from_grid([x], y)
    torch.testing.assert_close(spline(x), y)


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_from_grid_2d_interpolates_nodes(dtype):
    x = torch.linspace(0, 2, 6, dtype=dtype)
    y = torch.linspace(0, 3, 8, dtype=dtype)
    xx, yy = torch.meshgrid(x, y, indexing='ij')
    values = xx * yy + xx - yy
    spline = NdBSpline.from_grid([x, y], values)
    xi = torch.stack([xx, yy], dim=-1)
    torch.testing.assert_close(spline(xi), values)


def test_cubic_reproduces_cubic_polynomial():
    x = torch.linspace(0, 3, 10, dtype=torch.float64)
    y = _poly(x)
    spline = NdBSpline.from_grid([x], y, k=3)
    xq = torch.linspace(0, 3, 50, dtype=torch.float64)
    torch.testing.assert_close(spline(xq), _poly(xq), rtol=0, atol=1e-10)


def test_linear_spline_k1():
    x = torch.tensor([0.0, 1.0, 2.0, 3.0])
    y = torch.tensor([0.0, 2.0, 1.0, 3.0])
    spline = NdBSpline.from_grid([x], y, k=1)
    torch.testing.assert_close(spline(torch.tensor([0.5])), torch.tensor([1.0]))
    torch.testing.assert_close(spline(torch.tensor([1.5])), torch.tensor([1.5]))


def test_evaluate_grid_matches_call():
    x = torch.linspace(0, 1, 5)
    y = torch.linspace(0, 1, 7)
    xx, yy = torch.meshgrid(x, y, indexing='ij')
    values = torch.sin(xx) * torch.cos(yy)
    spline = NdBSpline.from_grid([x, y], values)
    xi = torch.stack([xx, yy], dim=-1)
    torch.testing.assert_close(spline.evaluate_grid([x, y]), spline(xi))


def test_trailing_dimensions():
    x = torch.linspace(0, 2, 6)
    y = torch.stack([x, x.square(), x.sin()], dim=-1)
    spline = NdBSpline.from_grid([x], y)
    torch.testing.assert_close(spline(x), y)


def test_first_derivative_1d():
    x = torch.linspace(0, 3, 10, dtype=torch.float64)
    y = _poly(x)
    spline = NdBSpline.from_grid([x], y, k=3)
    xq = torch.linspace(0.2, 2.8, 20, dtype=torch.float64)
    torch.testing.assert_close(spline(xq, nu=[1]), _poly_deriv(xq), rtol=0, atol=1e-9)


@pytest.mark.parametrize('bc_type', ['not-a-knot', 'clamped', 'natural'])
def test_boundary_conditions_interpolate_nodes(bc_type):
    x = torch.linspace(0, 2, 8)
    y = torch.exp(-x.square())
    spline = NdBSpline.from_grid([x], y, bc_type=bc_type)
    torch.testing.assert_close(spline(x), y)


def test_extrapolate_false_masks_outside_span():
    x = torch.linspace(0, 1, 5)
    y = x.square()
    spline = NdBSpline.from_grid([x], y, extrapolate=False)
    out = spline(torch.tensor([-0.1, 0.5, 1.1]))
    assert torch.isnan(out[0])
    torch.testing.assert_close(out[1], torch.tensor(0.25))
    assert torch.isnan(out[2])


def test_extrapolate_false_on_grid():
    x = torch.linspace(0, 1, 5)
    y = x.square()
    spline = NdBSpline.from_grid([x], y, extrapolate=False)
    xq = torch.tensor([-0.1, 0.0, 0.5, 1.0, 1.1])
    out = spline.evaluate_grid([xq])
    assert torch.isnan(out[0])
    torch.testing.assert_close(out[1:4], xq[1:4].square())
    assert torch.isnan(out[4])


def test_from_grid_rejects_too_few_points():
    x = torch.tensor([0.0, 1.0])
    y = torch.tensor([0.0, 1.0])
    with pytest.raises(ValueError, match='need at least'):
        NdBSpline.from_grid([x], y, k=3)


def test_from_grid_rejects_non_increasing_points():
    x = torch.tensor([0.0, 2.0, 1.0, 3.0])
    y = torch.tensor([0.0, 1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match='strictly increasing'):
        NdBSpline.from_grid([x], y)


def test_from_grid_rejects_shape_mismatch():
    x = torch.linspace(0, 1, 5)
    y = torch.linspace(0, 1, 4)
    with pytest.raises(ValueError, match='values has length'):
        NdBSpline.from_grid([x], y)


def test_call_rejects_wrong_query_dimension():
    x = torch.linspace(0, 1, 5)
    y = x.square()
    spline = NdBSpline.from_grid([x], y)
    with pytest.raises(ValueError, match='Expected last dim'):
        spline(torch.tensor([[0.0, 0.5, 1.0]]))


def test_evaluate_grid_rejects_wrong_axis_count():
    x = torch.linspace(0, 1, 5)
    y = x.square()
    spline = NdBSpline.from_grid([x], y)
    z = torch.linspace(0, 1, 3)
    with pytest.raises(ValueError, match='Expected 1 grid axes'):
        spline.evaluate_grid([x, z])


def test_knot_constructors():
    x = torch.tensor([0.0, 1.0, 2.0, 3.0])
    torch.testing.assert_close(
        not_a_knot(x, 3), torch.tensor([0.0, 0.0, 0.0, 0.0, 3.0, 3.0, 3.0, 3.0])
    )
    torch.testing.assert_close(
        augknt(x, 2), torch.tensor([0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 3.0, 3.0])
    )


def test_design_matrix_and_de_boor_evaluate_linear():
    x = torch.tensor([0.0, 1.0, 2.0])
    t = augknt(x, 1)
    c = torch.tensor([0.0, 2.0, 1.0])
    q = torch.tensor([0.5, 1.5])
    expected = torch.tensor([1.0, 1.5])
    torch.testing.assert_close(de_boor_batch(q, t, c, 1), expected)
    torch.testing.assert_close(design_matrix(q, t, 1) @ c, expected)


def test_public_helpers_derivative_and_span():
    x = torch.linspace(0, 3, 10, dtype=torch.float64)
    y = _poly(x)
    t, c = make_interp_spline_1d(x, y)
    assert num_coeffs(t, 3) == c.numel()
    td, cd, kd = bspline_derivative(t, c, 3)
    xq = torch.linspace(0.2, 2.8, 20, dtype=torch.float64)
    torch.testing.assert_close(de_boor_batch(xq, td, cd, kd), _poly_deriv(xq), rtol=0, atol=1e-9)
    assert find_span_batch(xq, t, 3).shape == xq.shape
    vals, _ = evaluate_all_bspl(t, 3, float(xq[0]))
    torch.testing.assert_close(vals.sum(), torch.tensor(1.0, dtype=xq.dtype))


def test_design_matrices_method():
    x = torch.linspace(0, 1, 5)
    y = torch.linspace(0, 1, 7)
    xx, yy = torch.meshgrid(x, y, indexing='ij')
    spline = NdBSpline.from_grid([x, y], torch.sin(xx) * torch.cos(yy))
    mats = spline.design_matrices([x, y])
    assert [m.shape for m in mats] == [(5, spline.c.shape[0]), (7, spline.c.shape[1])]


@pytest.mark.parametrize('ndim', [3, 4])
def test_scattered_points_with_trailing_channels(ndim):
    axes = [torch.arange(n + 2, dtype=torch.float64) for n in range(ndim)]
    grid = torch.meshgrid(*axes, indexing='ij')
    values = sum((i + 1) * v for i, v in enumerate(grid))
    spline = NdBSpline.from_grid(axes, torch.stack([values, -values], -1), k=1)
    q = torch.tensor([[0.2, 1.5, 2.2, 3.3], [0.8, 0.1, 1.3, 0.5]], dtype=values.dtype)[:, :ndim]
    expected = q @ torch.arange(1, ndim + 1, dtype=q.dtype)
    torch.testing.assert_close(spline(q), torch.stack([expected, -expected], -1))
    torch.testing.assert_close(spline(q[0]), torch.stack([expected[0], -expected[0]]))


@pytest.mark.parametrize('nu', [1, 2, 3, 4])
def test_derivative_design_matrix(nu):
    x = torch.tensor([0., 0.1, 0.5, 1., 2.], dtype=torch.float64)
    spline = NdBSpline.from_grid([x], _poly(x))
    q = torch.tensor([0., 0.3, 1.2, 2.], dtype=x.dtype)
    matrix, = spline.design_matrices([q], nu=[nu])
    assert matrix.shape == (q.numel(), x.numel())
    expected = [_poly_deriv(q), 6 * q + 4, torch.full_like(q, 6), torch.zeros_like(q)]
    torch.testing.assert_close(matrix @ spline.c, expected[nu - 1])


def test_spline_gradients():
    x = torch.arange(5, dtype=torch.float64)
    y = _poly(x).requires_grad_()
    q = torch.tensor([0.3, 1.7, 3.4], dtype=x.dtype, requires_grad=True)
    assert torch.autograd.gradcheck(lambda v, p: NdBSpline.from_grid([x], v)(p), (y, q))
    spline = NdBSpline.from_grid([x], y)
    grad, = torch.autograd.grad(spline(q).sum(), q)
    torch.testing.assert_close(grad, spline(q, nu=[1]))


def test_mesh_queries_have_independent_gradients():
    x = torch.arange(3.)
    spline = NdBSpline.from_grid([x, x], x[:, None] + 2 * x, k=1)
    axis = torch.tensor([0.2, 1.4])
    q = torch.stack(torch.meshgrid(axis, axis, indexing='ij'), -1).requires_grad_()
    grad, = torch.autograd.grad(spline(q).sum(), q)
    torch.testing.assert_close(grad, torch.tensor([1., 2.]).expand_as(q))


@pytest.mark.parametrize('k', [1, 3])
def test_integer_samples_preserve_fractional_queries(k):
    x = torch.arange(5)
    q = torch.tensor([0.5, 1.5])
    spline = NdBSpline.from_grid([x], x, k=k)
    torch.testing.assert_close(spline(q), q, check_dtype=False)
    t, c = make_interp_spline_1d(x, x, k=k)
    torch.testing.assert_close(de_boor_batch(q, t, c, k), q, check_dtype=False)


def test_integer_knots_and_coefficients():
    t = torch.tensor([0, 0, 1, 2, 2])
    c = torch.tensor([0, 1, 2])
    q = torch.tensor([0.5, 1.5])
    torch.testing.assert_close(NdBSpline([t], c, 1)(q), q)
    torch.testing.assert_close(de_boor_batch(q, t, c, 1), q)


def test_complex_samples_preserve_imaginary_part():
    x = torch.arange(5, dtype=torch.float64)
    y = torch.complex(x, x.square())
    q = torch.tensor([0.5, 1.5], dtype=x.dtype)
    spline = NdBSpline.from_grid([x], y)
    expected = torch.complex(q, q.square())
    torch.testing.assert_close(spline(q), expected)
    torch.testing.assert_close(de_boor_batch(q, spline.t[0], spline.c, 3), expected)


@pytest.mark.parametrize('n', [1, 4])
def test_piecewise_constant_knots(n):
    x = torch.arange(n, dtype=torch.float64)
    t = not_a_knot(x, 0)
    torch.testing.assert_close(t, torch.cat([x, x[-1:]]))
    q = torch.tensor([-0.5, 0., 0.8, 1., 3., 4.], dtype=x.dtype)
    expected = q.floor().clamp(0, n - 1)
    torch.testing.assert_close(NdBSpline.from_grid([x], x, k=0)(q), expected)
    torch.testing.assert_close(design_matrix(q, t, 0) @ x, expected)
