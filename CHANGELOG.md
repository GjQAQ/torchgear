# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.2a1] - 2026-12-23

### Added

- Public B-spline helpers under `torchgear.interpolate`: `not_a_knot`, `augknt`,
  `num_coeffs`, `find_span_batch`, `bspline_derivative`, `de_boor_batch`,
  `evaluate_all_bspl`, `design_matrix`, `make_interp_spline_1d`, and
  `NdBSpline.design_matrices`.

### Changed

- `resolve_submodule` gains `allow_parametrized` (default ``False``) to optionally
  accept names that refer to parametrized tensors.

### Fixed

- Correct scattered B-spline evaluation in three or more dimensions and
  preserve independent query gradients on rectilinear meshes.
- Restore backward propagation through de Boor evaluation and keep one
  design matrix column per original coefficient when taking derivatives.
- Preserve fractional queries with integer spline data and imaginary parts
  with complex samples. Use the final sample twice in degree-zero knot vectors.
- Make the `WrapperModule` example executable and include it in doctests.

## [0.2.1] - 2026-12-02

### Added

- `dtype_device` to infer `dtype` and `device` from the first tensor among mixed arguments, with optional same-dtype / same-device checks.
- `resolve_submodule` to resolve the submodule that owns a fully-qualified parameter or buffer name.

## [0.2.0] - 2026-07-31

### Added

- B-spline interpolation API under `torchgear.interpolate`.

## [0.1.0] - 2026-06-05

### Added

- Initial release: tensor math helpers (`abs2`, `expi`, `ssqrt`, …), shape utilities (`as1d`, `broadcastable`), and `nn.Module` mixins (`TorchgearModule`, device/dtype helpers, parameter freezing).

[Unreleased]: https://github.com/GjQAQ/torchgear/compare/v0.2.2a1...HEAD
[0.2.2a1]: https://github.com/GjQAQ/torchgear/compare/v0.2.1...v0.2.2a1
[0.2.1]: https://github.com/GjQAQ/torchgear/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/GjQAQ/torchgear/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/GjQAQ/torchgear/releases/tag/v0.1.0
