import pytest
import torch

from torchgear.tensor import ShapeError, as1d, broadcastable, dtype_device


def test_shape_error_is_runtime_error():
    assert issubclass(ShapeError, RuntimeError)


def test_as1d_default():
    x = torch.arange(4)
    y = as1d(x)
    assert y.shape == (4,)
    torch.testing.assert_close(y, torch.arange(4))


def test_as1d_flattens_multidimensional_input():
    x = torch.arange(6).reshape(2, 3)
    y = as1d(x)
    assert y.shape == (6,)
    torch.testing.assert_close(y, torch.arange(6))


@pytest.mark.parametrize(
    ('ndim', 'dim', 'expected_shape'),
    [
        (2, -1, (1, 6)),
        (2, 0, (6, 1)),
        (3, 1, (1, 6, 1)),
    ],
)
def test_as1d_ndim_and_dim(ndim, dim, expected_shape):
    x = torch.arange(6).reshape(2, 3)
    y = as1d(x, ndim=ndim, dim=dim)
    assert y.shape == expected_shape
    torch.testing.assert_close(y.reshape(-1), torch.arange(6))


@pytest.mark.parametrize(
    ('shapes', 'expected'),
    [
        (((), ()), True),
        (((3, 1), (1, 4)), True),
        (((3, 4), (3, 1)), True),
        (((3, 4), (2, 4)), False),
        (((5,), (3,)), False),
    ],
)
def test_broadcastable_shapes(shapes, expected):
    assert broadcastable(*shapes) is expected


def test_broadcastable_tensors():
    a = torch.randn(3, 1)
    b = torch.randn(1, 4)
    assert broadcastable(a, b) is True
    assert broadcastable(a.shape, b.shape) is True


def test_broadcastable_incompatible_tensors():
    a = torch.randn(3, 4)
    b = torch.randn(2, 4)
    assert broadcastable(a, b) is False


def test_broadcastable_rejects_mixed_arguments():
    a = torch.randn(3, 1)
    with pytest.raises(TypeError, match='must be all tensors or all shapes'):
        broadcastable(a, (3, 1))


def test_dtype_device_from_first_tensor():
    t = torch.zeros(2, dtype=torch.float64, device='cpu')
    assert dtype_device(1, None, t, torch.ones(1)) == (torch.float64, torch.device('cpu'))


def test_dtype_device_defaults_when_no_tensor():
    assert dtype_device(1, None, 'x') == (
        torch.get_default_dtype(),
        torch.get_default_device(),
    )
    assert dtype_device() == (torch.get_default_dtype(), torch.get_default_device())


def test_dtype_device_require_tensor():
    t = torch.ones(1, dtype=torch.float32)
    assert dtype_device(t, torch.zeros(1), require_tensor=True) == (torch.float32, t.device)

    with pytest.raises(TypeError, match='must be tensors'):
        dtype_device(t, 1, require_tensor=True)

    assert dtype_device(require_tensor=True) == (
        torch.get_default_dtype(),
        torch.get_default_device(),
    )


def test_dtype_device_same_dtype():
    a = torch.ones(1, dtype=torch.float32)
    b = torch.zeros(1, dtype=torch.float32)
    assert dtype_device(a, b, same_dtype=True) == (torch.float32, a.device)

    c = torch.ones(1, dtype=torch.float64)
    with pytest.raises(RuntimeError, match='Dtype mismatch'):
        dtype_device(a, c, same_dtype=True)


def test_dtype_device_same_device():
    a = torch.ones(1, device='cpu')
    b = torch.zeros(1, device='cpu')
    assert dtype_device(a, b, same_device=True) == (a.dtype, torch.device('cpu'))

    c = torch.ones(1, device='meta')
    with pytest.raises(RuntimeError, match='Device mismatch'):
        dtype_device(a, c, same_device=True)
