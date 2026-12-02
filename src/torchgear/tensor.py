import typing

import torch

__all__ = [
    'as1d',
    'broadcastable',
    'dtype_device',

    'ShapeError',
]

_Ts = torch.Tensor


class ShapeError(RuntimeError):
    """Raised when the shape of a tensor is invalid for some functions."""
    pass


def dtype_device(
    *values: typing.Any,
    require_tensor: bool = False,
    same_device: bool = False,
    same_dtype: bool = False,
) -> tuple[torch.dtype, torch.device]:
    """
    Infer ``dtype`` and ``device`` from the first tensor among ``values``.

    Non-tensor arguments are skipped unless ``require_tensor`` is ``True``.
    If no tensor is found, the current default dtype and device are returned.

    .. doctest:: dtype_device

        >>> import torch
        >>> import torchgear as tg
        >>> t = torch.ones(2, dtype=torch.float64)
        >>> tg.dtype_device(0, None, t)
        (torch.float64, device(type='cpu'))
        >>> tg.dtype_device(t, torch.zeros(1, dtype=torch.float64), same_dtype=True)
        (torch.float64, device(type='cpu'))

    :param values: Values to inspect.
    :param bool require_tensor: If ``True``, every argument must be a tensor;
        a non-tensor raises :py:exc:`TypeError`. If ``False`` (default),
        non-tensors are ignored.
    :param bool same_device: If ``True``, all tensors must share the same device;
        a mismatch raises :py:exc:`RuntimeError`.
    :param bool same_dtype: If ``True``, all tensors must share the same dtype;
        a mismatch raises :py:exc:`RuntimeError`.
    :return: ``(dtype, device)`` of the first tensor, or the torch defaults.
    :rtype: tuple[torch.dtype, torch.device]
    :raises TypeError: If ``require_tensor`` is ``True`` and a non-tensor is given.
    :raises RuntimeError: If ``same_device`` / ``same_dtype`` is ``True`` and
        tensors disagree.
    """
    dtype = device = None
    for value in values:
        if torch.is_tensor(value):
            if dtype is None:
                dtype, device = value.dtype, value.device
                if not require_tensor and not same_device and not same_dtype:
                    return dtype, device
            else:
                if same_dtype and value.dtype != dtype:
                    raise RuntimeError(
                        f'Dtype mismatch: expected {dtype}, got {value.dtype}'
                    )
                if same_device and value.device != device:
                    raise RuntimeError(
                        f'Device mismatch: expected {device}, got {value.device}'
                    )
        elif require_tensor:
            raise TypeError(
                f'All arguments of {dtype_device.__name__} must be tensors '
                f'when require_tensor=True, got {type(value)!r}'
            )

    if dtype is None:
        return torch.get_default_dtype(), torch.get_default_device()
    return dtype, device


def as1d(x: _Ts, ndim: int = 1, dim: int = -1) -> _Ts:
    """
    Transforms ``x`` into a ``ndim``-D tensor but arranges its all elements into dimension ``dim``.

    .. doctest:: as1d

        >>> import torch
        >>> import torchgear as tg
        >>> x = torch.arange(4)
        >>> tg.as1d(x)
        tensor([0, 1, 2, 3])

    :param Tensor x: A tensor with any shape.
    :param int ndim: Number of dimensions of resulted tensor.
    :param dim: The dimension to place elements in.
    :return: The transformed tensor.
    :rtype: Tensor
    """
    shape = [1 for _ in range(ndim)]
    shape[dim] = -1
    return x.reshape(shape)


@typing.overload
def broadcastable(*tensors: _Ts) -> bool:
    pass


@typing.overload
def broadcastable(*shapes: typing.Sequence[int]) -> bool:
    pass


def broadcastable(*tensors_or_shapes: typing.Sequence[int] | _Ts) -> bool:
    r"""
    Check whether some tensors or some tensor shapes are broadcastable.

    :param tensors_or_shapes: Some tensors or some tensor shapes.
    :return: Whether they are broadcastable.
    :rtype: bool
    """
    is_tensor = all(torch.is_tensor(x) for x in tensors_or_shapes)
    is_shape = all(isinstance(x, typing.Sequence) for x in tensors_or_shapes)
    if not is_tensor and not is_shape:
        raise TypeError(f'Arguments of {broadcastable.__name__} must be all tensors or all shapes, '
                        f'but got types {[type(x) for x in tensors_or_shapes]}')
    if is_tensor:
        shapes = [t.shape for t in tensors_or_shapes]
    else:
        shapes = tensors_or_shapes
    try:
        torch.broadcast_shapes(*shapes)
    except RuntimeError:
        return False
    else:
        return True
