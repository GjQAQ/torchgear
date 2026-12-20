torchgear.interpolate
=====================

Evaluating splines
------------------

Use ``NdBSpline.from_grid`` to fit samples, or construct ``NdBSpline(t, c, k)``
directly from knots and coefficients. As in SciPy's ``NdBSpline``, the last
axis of a query contains the coordinates of one point. For a one-dimensional
spline, a vector of query coordinates is also accepted.

.. doctest:: spline

   >>> import torch
   >>> import torchgear as tg
   >>> x = torch.arange(4)
   >>> spline = tg.interpolate.NdBSpline.from_grid([x], x.square(), k=1)
   >>> q = torch.tensor([0.5, 1.5], requires_grad=True)
   >>> values = spline(q)
   >>> values.detach()
   tensor([0.5000, 2.5000])
   >>> grad, = torch.autograd.grad(values.sum(), q)
   >>> torch.testing.assert_close(grad, spline(q.detach(), nu=[1]))

Integer samples and coefficients use PyTorch's default floating dtype.
For double precision, supply ``torch.float64`` samples and coordinates.
Complex samples use real coordinates. With ``k=0``, each interval takes
the value at its left endpoint and the last knot repeats the final coordinate.
At discontinuities, derivatives need not exist.

For positive degrees, query gradients can be computed away from knots.
Use ``nu`` for explicit partial derivatives. A derivative design matrix
acts on the original coefficients, so its column count stays constant.

API reference
-------------

.. automodule:: torchgear.interpolate
   :members:
   :undoc-members:
   :show-inheritance:
