# Getting started

GPRADFWI uses SI units. Distances are in meters, time is in seconds,
frequency is in hertz, and conductivity is in S/m. Arrays use Julia's
column-major order with dimensions `(nx, ny)`.

## Activate the package

From a clone of the repository, instantiate the package environment and load
the module:

```julia
using Pkg
Pkg.activate(".")
Pkg.instantiate()

using GPRADFWI
```

## Run a small forward model

The example below uses an explicit step count so that it remains quick enough
for an interactive check. `create_config` computes the spatially matched
`dy`, the time step, and the Ricker-wavelet delay.

```@example getting_started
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
deps = fill(2.0, config.nx, config.ny)
tau = fill(0.3e-9, config.nx, config.ny)
sigma = fill(0.005, config.nx, config.ny)

eps_inf[13:18, 13:16] .= 9.0
records = run_forward!(config, eps_inf, deps, tau, sigma, source)

(size = size(records), finite = all(isfinite, records))
```

Rows of `records` are time steps and columns are receivers. The source and
receiver indices must lie inside the configured grid, and the four material
maps must all have size `(config.nx, config.ny)`.

## Capture field snapshots

`run_forward_snapshots` returns the same receiver matrix together with copies
of the electric field at the requested time-step indices:

```@example getting_started
records, snapshots = run_forward_snapshots(
    config, eps_inf, deps, tau, sigma, source, [20, 40, 60]
)

(record_size = size(records), snapshot_sizes = size.(snapshots))
```

The snapshot path is intended for visualization. Gradient objectives call
`run_forward!` directly.

## Next steps

Use [Advanced use](advanced.md) for multi-pole media, inversion controls,
plot generation, and performance guidance. The [User guide](user-guide.md)
describes the update sequence, parameter packing, and failure messages.
