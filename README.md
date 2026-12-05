# GPRADFWI.jl

GPRADFWI simulates ground-penetrating radar and estimates subsurface material properties from recorded waveforms. Choose a 2D transverse-magnetic solver for profiles or a full-wave 3D Maxwell solver for volumetric surveys. Both support conductive materials, multiple Debye relaxation poles and absorbing boundaries.

## Install

In Julia 1.12, press `]` to enter package mode and run

```text
add https://github.com/jake-w-liu/GPRADFWI.jl
```

## Run a 3D shot

Place a y-directed electric dipole and record two field components at a receiver. Grid spacing is in metres, conductivity in S/m and relaxation time in seconds.

```julia
using GPRADFWI

grid = YeeGrid3D(32, 27, 23; spacing=0.01, npml=4)
model = DebyeModel3D(4.0, 0.006; strengths=1.8, relaxation_times=0.2e-9)
source = YeePoint3D(12, 14, 8, :Ey)
receivers = [YeePoint3D(18, 15, 9, c) for c in (:Ey, :Hz)]

t = ((1:180) .- 0.5) .* grid.dt
a = (pi * 0.9e9 .* (t .- 0.9e-9)).^2
pulse = 1e-6 .* (1 .- 2a) .* exp.(-a)  # dipole current moment in A·m
traces = forward3d(grid, model, source, receivers, pulse)
size(traces)  # (180, 2)
```

Use `forward3d_survey` for multiple shots and `run_fwi3d` to fit permittivity, conductivity or Debye parameters in selected voxels. Inversions offer a discrete adjoint on CPU and GPU, and Enzyme automatic differentiation on CPU. For 2D profiles, start with `create_config` and `run_forward!`. [2D example](examples/experiments.jl) · [3D inversion example](examples/run_inversion3d.jl)

The CPU path runs on Windows, Linux and macOS. For NVIDIA GPUs, load `CUDA` and pass `backend=CUDA.CUDABackend()`. On Apple silicon, load `Metal` and pass `backend=Metal.MetalBackend()`. Add the corresponding GPU package to your Julia environment first.

From a checkout, build the API reference with `julia --project=docs docs/make.jl`, then open `docs/build/index.html`. [Benchmarks](benchmarks/results)
