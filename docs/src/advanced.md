# Advanced use

## Multi-pole Debye media

`MultiPoleDebyeMedium` stores relaxation strengths and times with dimensions
`(nx, ny, npoles)`. Every active pole has nonnegative strength and a positive
relaxation time. A zero-strength pole may have a zero relaxation time.

```@example multipole
using GPRADFWI

config = create_config(
    nx = 30,
    ny = 24,
    dx = 0.01,
    fc = 500e6,
    npml = 4,
    src_ix = 15,
    src_iy = 8,
    rx_iy = 8,
    rx_ix_list = collect(6:3:24),
    nt = 80,
)

source = create_source(config)
eps_inf = fill(4.0, config.nx, config.ny)
sigma = fill(0.005, config.nx, config.ny)

pole_strengths = cat(
    fill(1.5, config.nx, config.ny),
    fill(0.5, config.nx, config.ny);
    dims = 3,
)
pole_times = cat(
    fill(0.2e-9, config.nx, config.ny),
    fill(0.8e-9, config.nx, config.ny);
    dims = 3,
)

medium = MultiPoleDebyeMedium(pole_strengths, pole_times)
records = run_forward_multipole!(config, eps_inf, medium, sigma, source)

(size = size(records), finite = all(isfinite, records))
```

`discrete_debye_susceptibility` evaluates the implemented recurrence at a
specified angular frequency and time step. It is useful when comparing the
discrete constitutive response with an analytical Debye model.

## Inversion controls

`run_fwi_multisource` uses one material model across several source
configurations. Its main controls are:

| Control | Meaning |
|:--|:--|
| `param_type` | Invert `:eps_inf`, `:sigma`, or interleaved `:both` parameters |
| `lower_bound`, `upper_bound` | Bounds for relative permittivity |
| `lower_bound_sigma`, `upper_bound_sigma` | Bounds for conductivity in S/m |
| `lambda`, `lambda_sigma` | First-order spatial-difference penalties |
| `lambda_damp`, `lambda_damp_sigma` | Quadratic damping toward the initial model |
| `eps_scale`, `sigma_scale` | Characteristic changes in relative permittivity and S/m for the L-BFGS coordinates. Bounds and penalties stay in physical units. |
| `gradient_backend` | CPU `:checkpointed`, `:enzyme`, `:adjoint` or `:finite_difference`. The default for a supplied device backend is `:adjoint`. |
| `block_size` | Maximum time steps per Enzyme reverse block. Defaults to the ceiling of the square root of the shot length. |
| `batch_size` | Maximum simultaneous device shots. Shots with differing time grids or CPML coefficients are grouped separately. |
| `callback` | Receives the accepted iterate and diagnostics after each iteration |

The initial model must lie inside the requested bounds. A negative sentinel of
`-1.0` makes `lambda_sigma` inherit `lambda` and makes
`lambda_damp_sigma` inherit `lambda_damp`.

For a new model, first compare `ad_gradient` with `fd_gradient` on a reduced
mask. Full finite differences require two objective evaluations per parameter
and are not intended for large inversion masks.

### Permittivity–conductivity cross-talk

With spatially fixed poles, a conductivity increment can absorb attenuation
caused by an omitted change in pole strength or relaxation time. The examples
compare fixed poles, variable poles, parameter scaling and different frequency
bands on the same acquisition.

[`fit_dispersive_inclusion`](@ref) fits one compact inclusion with shared
geometry and four interior values. It takes background maps, a search mask,
and a permittivity image obtained from the training gathers. A smooth contour
fit seeds a binary support whose boundary cells can then change individually.
Supply `sigma_profile` to fix conductivity at specified values and refit the
other active material parameters on the inferred support. A small change in
that profiled loss indicates weak conductivity resolution for that geometry.
The returned singular values describe the scaled, training-data material
Jacobian. Evaluate generalization with gathers excluded from both the initial
image and the fit. The cellwise inversion remains applicable to media with
multiple inclusions or smooth material variations.

## Plot generated data

The figure scripts use PlotlySupply.jl and accept explicit data and output
directories. Run a data-producing example first, then point the plotting
script at those persisted files:

```bash
GPR_DATADIR=/absolute/path/to/data \
GPR_FIGDIR=/absolute/path/to/figs \
julia --project=. examples/figure_generation.jl
```

The specialized plotting entry points are
`figure_generation_m1_m3.jl`, `figure_generation_joint.jl`, and
`figure_generation_revision.jl`. Each script exits if an expected CSV input is
absent.

## Performance guidance

The default CPU inversion checkpoints complete Yee fields, polarization and CPML
history. At each reverse block, Enzyme regenerates the local tape from its saved
boundary. `checkpointed_gradient` reports the stored boundary bytes and the
number of replayed steps. `gradient_backend=:enzyme` differentiates the whole
shot directly. For permittivity or conductivity at fixed poles, the hand
adjoint stores only the selected electric nodes through time. Four-material
sensitivities, including relaxation time in seconds, are available through
[`debye_gradient`](@ref).

### Accelerated surveys

Install the GPU backend in an application environment containing the package.
From the package directory the following sets up an NVIDIA environment.

```julia
using Pkg
Pkg.activate("gpu-env")
Pkg.develop(path=pwd())
Pkg.add(["CUDA", "KernelAbstractions"])
```

With that environment active, pass `backend=CUDA.CUDABackend()` after
`using CUDA` to either inversion driver. For Apple GPUs install Metal,
load it with `using Metal`, and pass `backend=Metal.MetalBackend()`.
Field precision defaults to Float64 on double-capable backends and Float32
on Metal. The `precision` keyword allows an explicit choice.
CPU execution uses the package environment alone. A shot batch of size one
reuses its workspace across compatible shots. Larger batches use additional
memory to propagate several sources in each kernel launch. The trajectory
occupies `sizeof(precision) * count(mask) * (nt + 1)` bytes per active shot
for either material parameter or both. Device scratch arrays add to this count.

For a given survey, compare `device_survey(...; gradient=false)` with its
gradient-enabled call to time the scalar objective and its discrete adjoint.
The device test runner accepts `cuda` or `metal`, e.g.
`julia --project=gpu-env test/runtests_device.jl cuda`.

Warm the requested gradient once before timing it. Report cumulative managed
allocations, post-GC live heap, and process resident memory separately because
they measure different quantities.
