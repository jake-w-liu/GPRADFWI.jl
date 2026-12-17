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

Use `:both` to fit permittivity and conductivity together. In 3D, `param_type=:material` also fits each pole's strength and relaxation time. The `on_stop` keyword of `run_fwi` and `run_fwi_multisource` accepts a function that receives the stopping reason once. The possible values are `:projected_gradient`, `:iteration_limit` and `:line_search`. Use `callback` for the initial state and each accepted update.

The default 2D CPU gradient, `:checkpointed`, differentiates the coefficients within the bounding box of the selected cells. Its reverse pass stores 2 + N values per box cell and time step for N poles, plus one value per receiver and time step. The four-property gradient `debye_gradient` stores four values per box cell and time step. If the box values fit in 256 MiB the solver uses one sweep. Otherwise it recomputes blocks of time steps. The separate `:enzyme` option differentiates the full 2D solve in one call per shot.

The 2D checkpointed solver scales the reverse seed by a power of two and restores the gradient units before combining shots. This preserves small derivatives of attenuated arrivals. Very large sources can require an extra forward pass to choose the scale. If a unit or reduced seed risks losing a weak derivative, the solver evaluates the gradient again with a larger seed. If that initial scale gives a nonfinite component, a second pass with a unit seed can recover it. Its `stats.replayed_steps` includes the scale check and any extra evaluation. The direct solver can carry two seeds in one reverse pass. The native 2D forward and reverse loops use the caller's floating-point mode for normal time steps. Julia's default gradual underflow preserves weak arrivals when a subnormal magnetic update contributes to a normal electric field. For subnormal time steps these loops flush subnormal values to zero. Native 3D loops preserve subnormals if any material, grid or CPML coefficient is subnormal. The native Float32 reverse sweep also preserves subnormals when a large field or coefficient requires a smaller normalized seed. Other native 3D sweeps flush subnormal values to zero. Each thread restores its previous mode.

For a user-defined scalar objective, `ad_gradient(f, x)` uses a unit seed. With a Float64 objective, `seed_exponent=k` starts the reverse pass at `2^k` and rescales the result. Use this option only when the derivative scale is known. A nonfinite gradient raises `DomainError`. Intermediate underflow can still give a finite result, so check sensitive cases against a directional derivative.

For a 3D gradient, call `gradient3d` for the discrete adjoint or `ad_gradient3d` for Enzyme. The latter stores the box values for each of the three electric components, plus one value per receiver and time step. It chooses blocks in the same way as the 2D checkpointed gradient. Use `segment_size` for a second level of blocks.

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

In row `n`, the electric sample is at `n * grid.dt` in V/m and the magnetic sample is at `(n - 0.5) * grid.dt` in A/m. For multiple shots, pass the sources, receiver lists, and waveforms to `forward3d_survey`. Both `run_forward_survey` in 2D and `forward3d_survey` in 3D return gathers in linear shot order, including for matrix views.

## CPU and GPU execution

The CPU solver is tested on 64-bit Windows, Linux, and macOS using the latest GitHub-hosted runner images. Start Julia with `julia +1.13.5 --threads=auto` to enable CPU threading. Larger 3D grids are stepped on several threads, and the shots of a 2D objective evaluation or discrete-adjoint gradient run concurrently. For Enzyme gradients, use one default thread and N interactive threads, for example `julia +1.13.5 --threads=1,4`. The 3D Enzyme gradient can distribute shots across those four interactive threads. Extra default threads can slow down the differentiated time step. For GPU execution, add the device package to your Julia environment and load it before choosing the backend. The device package must support KernelAbstractions 0.10 (CUDA.jl 6.5.1 or later, Metal.jl 1.12.1 or later); Pkg selects such a version when the package is added to the same environment as GPRADFWI.

| Device | Load | Backend |
|---|---|---|
| NVIDIA GPU | `using CUDA` | `CUDA.CUDABackend()` |
| Apple silicon GPU | `using Metal` | `Metal.MetalBackend()` |

Pass the backend with `backend=...` to the survey and inversion functions or to `forward3d`. For the single-shot 2D `run_forward!`, pass it as the first argument. GPU inversions use the discrete adjoint. Field precision defaults to `Float64` where supported and `Float32` on Metal. When a shot contains residuals of widely different magnitudes, the Float32 adjoint can reuse the forward trajectory for additional reverse sweeps. Each sweep processes a separate range of residual magnitudes, and the solver sums their gradients in Float64.

Enzyme generates derivative code with fast-math flags by default, which lets the compiler reorder floating-point sums. Such reordering can change the last bits of the gradient between Julia processes. To disable it, call `GPRADFWI.Enzyme.API.fast_math!(false)` before the first gradient. Keep the compiler, thread configuration, hardware and inputs fixed when checking repeatability. The article experiments turn fast-math off before computing gradients.

## Reproducing the article

The folder [paper](paper) holds the scripts and the data tables behind the article on automatic differentiation for GPR full-waveform inversion in dispersive media (Computers & Geosciences). Its [README](paper/README.md) lists the commands that regenerate the inversions, the tables of counted costs and memory, the figures and every number quoted in the text.

## Examples and API reference

The examples include a forward and gradient calculation, a multi-source dispersive inversion, and a volumetric material inversion. [2D gradients](examples/experiments.jl) · [2D joint inversion](examples/run_dispersive_joint.jl) · [3D inversion](examples/run_inversion3d.jl)

From the checkout root, install the dependencies, run the tests and gradient example, and build the API reference.

```sh
julia +1.13.5 --startup-file=no --threads=1,4 --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
julia +1.13.5 --startup-file=no --threads=1,4 --project=. examples/experiments.jl
julia +1.13.5 --startup-file=no --threads=1,4 --project=docs docs/make.jl
```

To generate and verify the default joint inversion, use the same directory and scene name in both commands.

```sh
julia +1.13.5 --threads=1,4 --project=. examples/run_dispersive_joint.jl OUTPUT cpu primary
julia +1.13.5 --threads=1,4 --project=. examples/verify_dispersive_joint.jl OUTPUT primary
```

Omitting the scene from the verification command requires results for all three scenes.

Open `docs/build/index.html` to browse the guide and API. GPRADFWI is distributed under the [MIT license](LICENSE).
