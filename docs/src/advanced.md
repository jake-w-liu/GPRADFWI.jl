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
| `callback` | Receives the accepted iterate and diagnostics after each iteration |

The initial model must lie inside the requested bounds. A negative sentinel of
`-1.0` makes `lambda_sigma` inherit `lambda` and makes
`lambda_damp_sigma` inherit `lambda_damp`.

For a new model, first compare `ad_gradient` with `fd_gradient` on a reduced
mask. Full finite differences require two objective evaluations per parameter
and are not intended for large inversion masks.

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

Reverse-mode AD retains the forward trajectory. Grid size, time-step count,
and source count therefore affect both runtime and memory. The multi-source
driver accumulates gradients one source at a time, which keeps only one source
trajectory active. On memory-constrained machines, run full-scale reverse
jobs serially.

Warm the requested gradient once before timing it. Report cumulative managed
allocations, post-GC live heap, and process resident memory separately because
they measure different quantities.
