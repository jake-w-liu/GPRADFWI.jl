# GPRADFWI.jl

`GPRADFWI.jl` is a Julia package for two-dimensional TM-mode ground-penetrating radar full-waveform inversion in dispersive media. The package combines:

- a Yee-grid FDTD forward solver,
- single- and multi-pole Debye dispersion through auxiliary differential equations,
- CPML absorbing boundaries, and
- gradient computation through Enzyme.jl reverse-mode automatic differentiation.

This site documents the reusable package API and example entry points. Manuscript assets are maintained separately from the package interface.

## Package structure

- `src/types.jl`: simulation and inversion data structures
- `src/sources.jl`: source-waveform generation
- `src/debye.jl`: Debye ADE coefficients
- `src/cpml.jl`: CPML setup
- `src/fdtd.jl`: forward simulation and differentiable misfit
- `src/multipole.jl`: multi-pole Debye forward simulation
- `src/checkpoint.jl` implements replay of complete Yee, CPML and polarization states.
- `src/hand_adjoint.jl` implements the matched discrete adjoint.
- `src/device.jl` propagates batches of shots and their adjoints on a kernel backend.
- `src/inversion.jl`: finite-difference gradients, AD gradients, and FWI drivers

## Installation

```julia
using Pkg
Pkg.activate(".")
Pkg.instantiate()
```

## Quick start

```julia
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

src = create_source(config)

eps_inf = fill(4.0, config.nx, config.ny)
deps = fill(2.0, config.nx, config.ny)
tau = fill(0.3e-9, config.nx, config.ny)
sigma = fill(0.005, config.nx, config.ny)

rec_data = run_forward!(config, eps_inf, deps, tau, sigma, src)
```

The executable version of this example, including field snapshots, is in
[Getting started](getting-started.md).

## Main public entry points

- `create_config`: build a simulation configuration from grid, source, and receiver settings
- `create_source`: generate the source time series
- `run_forward!`: run the FDTD solver and record receiver traces
- `run_forward_snapshots`: run the forward solve while saving selected field snapshots
- `run_forward_multipole!`: run the multi-pole Debye forward solver
- `fd_gradient`: finite-difference reference gradient
- `ad_gradient`: Enzyme-based reverse-mode gradient for a scalar objective
- `checkpointed_gradient` evaluates the discrete gradient by block replay.
- `debye_gradient` differentiates permittivity, pole strength, relaxation time and conductivity.
- `hand_adjoint_gradient` evaluates the explicit discrete adjoint for fixed poles.
- `run_forward_survey` records one receiver gather per shot on a CPU or GPU.
- `device_survey` accumulates a survey objective and gradient with a configurable shot batch.
- `run_fwi_multipole` estimates permittivity with a multi-pole material.
- `fit_dispersive_inclusion` estimates the geometry and four material properties of a single compact inclusion in a known host.
- `run_fwi`: minimal single-source inversion helper
- `run_fwi_multisource`: bounded and regularized multi-source inversion driver used by the paper scripts

## Related pages

- [Getting started](getting-started.md): a small executable forward model
- [Advanced use](advanced.md): multi-pole media, inversion controls, and plotting
- [User guide](user-guide.md): numerical conventions and troubleshooting
- [Examples](examples.md): experiment scripts and reproducibility workflow
- [API](api.md): exported package types, functions, and constants
