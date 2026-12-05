# User guide

## Package structure

| File | Responsibility |
|:--|:--|
| `types.jl` | Configurations, material types, and inversion results |
| `sources.jl` | Ricker-wavelet sampling |
| `cpml.jl` | CPML coefficients and state arrays |
| `debye.jl` | Single-pole Debye coefficients |
| `fdtd.jl` | Single-pole forward model and differentiable objective |
| `multipole.jl` | Multi-pole forward model and objective |
| `checkpoint.jl` | Block replay and Enzyme reverse pass |
| `hand_adjoint.jl` | Discrete adjoint with storage at selected electric nodes |
| `device.jl` | Portable grid and shot-parallel forward and adjoint kernels |
| `inversion.jl` | Finite differences, Enzyme gradients, and inversion drivers |

## Time stepping and source convention

The solver uses a two-dimensional TM Yee grid. Each step updates the magnetic
fields from the current electric field, updates the electric field and Debye
polarization from the new magnetic fields, adds the soft source to both
electric field and polarization, and records receiver samples.

`create_source` evaluates the Ricker wavelet at
`(n - 0.5) * config.dt`. This is the current sample midway between the two
integer-time electric fields in Ampère's update. The single-pole
constitutive update is

```math
P^{n+1}=c_1P^n+c_2E^{n+1},
```

with the electric field and polarization solved as one coupled recurrence.
For a finite pole and a time increment `h ≤ τ`, the polarization retention
factor is `(2τ-h)/(2τ+h)`. For a field step longer than `τ`, the solver
holds the end-of-step electric field fixed and multiplies the retention
factors for increments of length `τ` and a final fractional increment.
Their product gives `c₁`, with `c₂ = ε₀ Δε (1-c₁)`. This keeps the pole
passive at coarse time steps. Phase and attenuation at frequencies of
interest still depend on temporal and spatial resolution. A zero-time
single pole adds its strength directly to the static permittivity.

## Parameter packing

`forward_misfit` and both inversion drivers traverse selected cells with the
second grid index outermost and the first grid index innermost. For
`param_type=:both`, each cell contributes permittivity first and conductivity
second. `FWIResult` stores the final accepted model, not the best historical
iterate.

## Choosing a model size

`create_config` sets the vacuum CFL fraction to 0.99. If `nt=0`, it chooses a
step count from the domain crossing time and source period. This automatic
choice is a starting point, not a guarantee that a late scattered arrival is
captured. Check the last sample time against the travel paths needed by the
model.

CPML width must be smaller than half the minimum grid dimension. `npml=0`
selects the finite no-CPML path and is mainly useful for reduced analytical or
unit checks.

## Error handling

The public forward and inversion paths reject inconsistent map shapes,
receiver-data dimensions, source lengths, parameter-vector lengths, invalid
material values, infeasible bounds, and non-finite objectives or gradients.
Common errors have direct remedies:

- `DimensionMismatch` for a material map: resize every map to `(nx, ny)`.
- `DimensionMismatch` for observations: use `(nt, number_of_receivers)`.
- `DomainError` for an initial model: place every selected value inside the
  requested bounds.
- An active pole in `MultiPoleDebyeMedium` requires a strictly positive relaxation
  time. The single-pole solver also supports the instantaneous limit `tau=0`.
- A line-search stop without an exception: inspect the final accepted iterate
  and gradient history; the driver does not commit a non-decreasing step.

## Verification commands

Run the package tests, the independent directional-gradient example, and the
documentation build from the package root:

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
julia --project=. examples/experiments.jl
julia --project=docs docs/make.jl
```

The first command covers solver contracts and numerical checks. The second
compares an Enzyme directional derivative with a central finite difference.
The third runs doctests, checks the exported API, and rejects documentation
errors.
