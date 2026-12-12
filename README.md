# GPRADFWI.jl

GPRADFWI is a Julia package for ground-penetrating radar simulation and full-waveform inversion. It propagates electromagnetic fields through conductive, dispersive materials and fits subsurface properties to receiver waveforms.

| | 2D profiles | 3D surveys |
|---|---|---|
| Fields | Transverse-magnetic propagation with `Ez`, `Hx`, and `Hy`. Receivers record `Ez`. | Full Maxwell propagation. Receivers can record any of the six electric and magnetic components. |
| Materials | Gridded permittivity, conductivity, and single- or multi-pole Debye dispersion | Uniform or voxel-wise properties, with any number of Debye poles |
| Surveys | `run_forward_survey` and `run_fwi_multisource` | `forward3d_survey` and `run_fwi3d`, with a receiver list and waveform for each transmitter |

Both solvers use staggered Yee grids with convolutional perfectly matched layers (CPML) for absorbing boundaries. Inversions support parameter masks, physical bounds, spatial regularization, and gradients from a discrete adjoint or Enzyme automatic differentiation.

## Installation

In Julia 1.13, press `]` to enter package mode and run

```text
add https://github.com/jake-w-liu/GPRADFWI.jl
```

## Simulate a 2D profile

Place a transmitter and four receivers on a line above a permittivity anomaly. Material maps use relative permittivity, Debye relaxation strength, relaxation time in seconds, and conductivity in S/m.

```julia
using GPRADFWI

config = create_config(nx=40, ny=32, dx=0.01, fc=750e6, npml=5, nt=150,
                       src_ix=10, src_iy=9, rx_iy=9, rx_ix_list=[10, 14, 18, 22])
shape = (config.nx, config.ny)
background = fill(4.0, shape)
permittivity = copy(background)
permittivity[14:17, 11:14] .= 5.0
strength = fill(1.8, shape)
tau = fill(0.2e-9, shape)
sigma = fill(0.006, shape)

wave = create_source(config)
gather = run_forward!(config, permittivity, strength, tau, sigma, wave)
size(gather)  # (150, 4), time samples by receiver
```

## Fit a material property

Use the 2D gather as synthetic observations and start the inversion from the uniform background. The mask selects the cells the optimizer can update.

```julia
mask = falses(shape)
mask[14:17, 11:14] .= true
fit = run_fwi(config, gather, wave, background, strength, tau, sigma, mask;
              param_type=:eps_inf, gradient_backend=:adjoint, max_iter=5, verbose=false)
fit.eps_inf_est[mask]  # fitted relative permittivity
fit.loss_history       # initial loss and each accepted update
```

Use `:both` to fit permittivity and conductivity together. In 3D, `param_type=:material` also fits each pole's strength and relaxation time. The CPU Enzyme gradients differentiate only the coefficients of the bounding box of the selected cells. In 2D their reverse pass stores 2 + N values per box cell and time step for N poles (four for the four-property gradient `debye_gradient`), one value per receiver and time step, and no other field values. It runs in one sweep when the box values fit in 256 MiB and otherwise in blocks of time steps that it recomputes. The 3D gradient stores the box values for each of the three electric components, again with one value per receiver and time step, and chooses its blocks in the same way; a second level of blocks is available through `segment_size`. For direct 3D gradient evaluation, use `gradient3d` for the discrete adjoint or `ad_gradient3d` for Enzyme.

## Simulate a 3D shot

Place a y-directed electric dipole and record an electric and a magnetic component at the same grid index. Grid spacing is in metres. The dipole waveform is a current moment in A·m sampled halfway between electric-field updates.

```julia
using GPRADFWI

grid = YeeGrid3D(32, 27, 23; spacing=0.01, npml=4)
model = DebyeModel3D(4.0, 0.006; strengths=1.8, relaxation_times=0.2e-9)
source = YeePoint3D(12, 14, 8, :Ey)
receivers = [YeePoint3D(18, 15, 9, c) for c in (:Ey, :Hz)]

t = ((1:180) .- 0.5) .* grid.dt
a = (pi * 0.9e9 .* (t .- 0.9e-9)).^2
pulse = 1e-6 .* (1 .- 2a) .* exp.(-a)
traces = forward3d(grid, model, source, receivers, pulse)
size(traces)  # (180, 2), columns in receiver-list order
```

In row `n`, the electric sample is at `n * grid.dt` in V/m and the magnetic sample is at `(n - 0.5) * grid.dt` in A/m. For multiple shots, pass the sources, receiver lists, and waveforms to `forward3d_survey`.

## CPU and GPU execution

The CPU solver runs on Windows, Linux, and macOS. Start Julia with `julia --threads=auto` to enable CPU threading: larger 3D grids are stepped on several threads, and the shots of a 2D objective evaluation or discrete-adjoint gradient run concurrently. For Enzyme gradients, start Julia with `julia --threads=1,N` instead. Enzyme generates slower code when Julia has more than one default thread, and the shots of a 3D Enzyme gradient then run concurrently on the `N` interactive threads. For GPU execution, add the device package to your Julia environment and load it before choosing the backend. The device package must support KernelAbstractions 0.10 (CUDA.jl 6.5.1 or later, Metal.jl 1.12.1 or later); Pkg selects such a version when the package is added to the same environment as GPRADFWI.

| Device | Load | Backend |
|---|---|---|
| NVIDIA GPU | `using CUDA` | `CUDA.CUDABackend()` |
| Apple silicon GPU | `using Metal` | `Metal.MetalBackend()` |

Pass the backend with `backend=...` to the survey and inversion functions or to `forward3d`. For the single-shot 2D `run_forward!`, pass it as the first argument. GPU inversions use the discrete adjoint. Field precision defaults to `Float64` where supported and `Float32` on Metal.

## Reproducing the article

The folder [paper](paper) holds the scripts and the data tables behind the article on automatic differentiation for GPR full-waveform inversion in dispersive media (Computers & Geosciences). Its [README](paper/README.md) lists the commands that regenerate the inversions, the timing tables, the figures and every number quoted in the text.

## Examples and API reference

The examples include a forward and gradient calculation, a multi-source dispersive inversion, and a volumetric material inversion. [2D gradients](examples/experiments.jl) · [2D joint inversion](examples/run_dispersive_joint.jl) · [3D inversion](examples/run_inversion3d.jl) · [Benchmarks](benchmarks/results)

From a checkout, run the tests and build the searchable API reference with

```sh
julia --project=. -e "using Pkg; Pkg.test()"
julia --project=docs docs/make.jl
```

Open `docs/build/index.html` to browse the guide and API. GPRADFWI is distributed under the [MIT license](LICENSE).
