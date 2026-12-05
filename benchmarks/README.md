# Debye–CPML gradient benchmarks

From the package root, instantiate both Julia environments and run the same
acquisition against the current solver and the reference revision.

```sh
git worktree add --detach ../GPRADFWI-reference 3103aed405da9295c7e69aa50cedc4f16544d0dd
julia +1.12 --project=../GPRADFWI-reference -e 'using Pkg; Pkg.instantiate()'
julia +1.12 --project=. -e 'using Pkg; Pkg.instantiate()'
julia +1.12 --startup-file=no --project=. examples/benchmark_gradients.jl medium results-medium.csv 3 22 ../GPRADFWI-reference
julia +1.12 --startup-file=no --project=. examples/benchmark_gradients.jl primary results-primary.csv 2 33 ../GPRADFWI-reference
julia +1.12 --startup-file=no examples/estimate_3d_resources.jl > resources_3d.csv
```

The CPU benchmark differentiates the sum of the five-shot or three-shot
least-squares data misfits with respect to the selected relative permittivities.
The timing tables use solver revisions `1a0098911c54ae97473a1b6368b80717ab6a8988`
and `3103aed405da9295c7e69aa50cedc4f16544d0dd` (reference). Both used Julia
1.12.7 and Enzyme 0.13.129. To repeat the recorded revision, check out the
first commit in a second directory and pass that directory to `--project`
when invoking the benchmark script from this checkout.
Each row measures one complete survey after compilation. The forward row
evaluates the least-squares objective, including parameter unpacking, wave
propagation, receiver sampling and residual summation. The two timing ratios
divide each method's median by the current forward median and by the forward
median from the method's own revision, respectively. The hand method
stores electric traces at the selected cells. The reference hand adjoint
retains the entire wavefield and absorbing-boundary history. Direct AD differentiates the
entire forward objective. One-block AD differentiates the time step and
material coefficients separately and retains the full time interval in one
block. Checkpointed AD uses the same derivative and saves restart states at
the selected block interval. Every gradient is checked against the hand
gradient and two central directional differences.

Both recorded solver revisions independently reproduce identical observed
traces for both surveys. The benchmark passes the same observations to all
workers and verifies a checksum over the concatenation of the Float64
receiver arrays in shot and column-major order.

Each backend runs in its own Julia process with one solver thread. Memory
sampling takes place in a separate solve after compilation. The sampled peak
is a lower bound on process residency during that solve. OS high-water marks
before and after the memory trial include Julia, compilation and model setup.
Timed allocations count cumulative Julia-managed bytes for the complete
survey. The explicit history columns identify the array payload retained for
one shot. The current hand adjoint stores selected electric samples and the
reference hand adjoint stores full wavefield trajectories. The two block AD
methods count only persistent restart states, so one-block AD reports zero
bytes in that column. The direct AD methods leave it empty because Enzyme
owns the tape. Process memory includes compiler-managed tape for all AD
methods. The source fingerprint covers the CPU physics and adjoint source
files loaded by each worker.

The three-shot survey uses an 80 × 64 grid, 456 steps and 357 adjustable
permittivities. The five-shot survey uses a 200 × 170 grid, 1,028 steps and
2,091 adjustable permittivities. Times are medians of three and two warmed
repetitions, respectively. The last column is the process high-water mark
after the five-shot memory trial. GB uses decimal units. [Three-shot measurements](results/matched_medium.csv) · [Five-shot measurements](results/matched_primary.csv)

| CPU method | Three shots (s) | Five shots (s) | Five-shot high-water (GB) |
|---|---:|---:|---:|
| Forward objective | 0.0117 | 0.406 | 0.852 |
| Hand adjoint | 0.0748 | 1.779 | 0.928 |
| Direct AD | 0.430 | 10.169 | 3.768 |
| One-block AD | 0.350 | 7.548 | 3.453 |
| Checkpointed AD | 0.379 | 4.524 | 1.015 |
| Reference forward objective | 0.0651 | 1.522 | 0.757 |
| Reference hand adjoint | 0.378 | 5.960 | 2.553 |
| Reference direct AD | 21.376 | 913.552 | 25.242 |

On the five-shot survey, 33-step blocks retained 37.40 MB of restart states
per shot and replayed 5,115 time steps across the survey. The compact hand
adjoint retained 17.21 MB of electric traces per shot. The two AD block
gradients agreed with the hand adjoint to a relative L2 error of 3.03 × 10⁻¹⁵
or less. Their directional derivatives agreed with the central difference
at step size 0.001 to within a relative error of 3.68 × 10⁻⁹.

Two smaller examples use different physics. `run_hand_adjoint_baseline.jl`
compares three gradients on a nondispersive grid with fixed electric
boundaries. `benchmark_timing.jl` measures single-shot forward, AD and
coordinate finite-difference timings in a conductive medium with zero Debye
strength. `run_revision_validations.jl` also compares monolithic AD and
finite-difference inversions on a 49-parameter Debye–CPML problem.

The 3D table contains analytical byte and replay counts for the layout and
acquisition specified in the estimator. Its 1,260 cubic-grid time steps cover
the duration of the 1,028-step primary 2D survey at the same fraction of the
vacuum CFL limit. Its state traffic estimate assumes one full read and write
per component per step. Stencil reuse, coefficient loads and cache behavior
will affect hardware traffic. The field-component and time-step counts follow
the three-dimensional Yee curl equations and CFL condition. [Resource table](results/resources_3d.csv) · [gprMax modelling guide](https://docs.gprmax.com/en/latest/gprmodelling.html#basic-concepts)

On the benchmark host Julia reports 68.04 GB of physical memory. For one
single-pole 3D shot, storing the complete trajectory requires 602.98 GB
under the estimator's layout. With 36-step blocks the explicit trajectory
requires 33.95 GB per active shot, or 169.75 GB for five concurrent shots.
Compiler tape, coefficients, receiver data and work arrays add to those
trajectory requirements.

## Device surveys

The primary survey uses five 200 × 170 grids, 1,028 time steps per shot, 44 receivers per shot and 2,091 active permittivities. Each timing includes model setup, host/device transfers, synchronization and accumulation over all shots. Julia 1.12.7, CUDA.jl 5.11.2 and an NVIDIA RTX PRO 4000 Blackwell produced the tables below. Each median uses five warmed repetitions.

| Float64 discrete adjoint | Median seconds | Cumulative device allocation | Peak electric history |
|---|---:|---:|---:|
| One CPU solver thread | 1.757 | 0 | 17.21 MB |
| Independent GPU calls | 0.248 | 107.80 MB | 17.21 MB |
| Shared GPU workspace, one shot at a time | 0.239 | 21.56 MB | 17.21 MB |
| Five simultaneous GPU shots | 0.0522 | 101.75 MB | 86.07 MB |

The five-shot Float64 gradient agreed with the CPU hand adjoint to a relative L2 error of 8.65 × 10⁻¹⁶. Float32 took 0.0476 s and used 43.03 MB of electric history, with a gradient error of 1.92 × 10⁻⁶ against the same Float64 reference. MB uses decimal units. The tables include trace and objective errors, host allocations and forward-only timings. [Float64 measurements](results/cuda_float64.csv) · [Float32 measurements](results/cuda_float32.csv)

Fifty iterations of the scaled cellwise joint inversion took 118.5 s on one CPU thread and 4.80 s with five simultaneous CUDA shots. Both runs ended at objective 735.813 with the same permittivity and conductivity recovery metrics to the recorded precision. These wall times are single inversion runs. [CPU inversion](results/primary_inversion.csv) · [CUDA inversion](results/primary_inversion_cuda.csv)

From the package root, select an environment containing GPRADFWI, KernelAbstractions and the vendor package. Apple GPU runs use `metal` and `Float32`. [Installation and backend settings](../docs/src/advanced.md)

```sh
julia +1.12 --project=gpu-env examples/benchmark_device.jl cuda cuda64.csv Float64
julia +1.12 --project=gpu-env examples/benchmark_device.jl cuda cuda32.csv Float32
julia +1.12 --project=gpu-env test/runtests_device.jl cuda
```

## Inversion and propagation experiments

```sh
julia +1.12 --project=. examples/run_primary_background.jl results cpu
julia +1.12 --project=. examples/run_multipole_inversion.jl results
julia +1.12 --project=. examples/run_survey_inversions.jl results cpu
julia +1.12 --project=. examples/analyze_joint_crosstalk.jl primary results
julia +1.12 --project=gpu-env examples/run_dispersive_joint.jl results cuda primary all
julia +1.12 --project=gpu-env examples/run_dispersive_joint.jl results cuda primary_aperture clean
julia +1.12 --project=. examples/run_dispersive_joint.jl results cpu asymmetric all
julia +1.12 --project=. examples/verify_dispersive_joint.jl results
julia +1.12 --project=. examples/validate_plane_wave.jl plane_wave.csv
```

* **Background calibration.** A smoothed, vertically displaced host gave 13.43% median permittivity contrast recovery in 15 iterations. Fitting six host parameters with four sources reduced the unused center-source host loss from 206,897 to 8,891. Starting the five-shot field inversion from that host increased contrast recovery to 42.58%. [Primary background comparison](results/primary_background.csv)
* **Double-pole inversion.** Three transmitters train the 544-cell inversion and two evaluate the predicted traces. Allowing the layered host and coarse target-region permittivity to vary reduced held-out relative residual from 0.335 with a fixed incorrect host to 0.159. The known-host control reached 0.073. [Inversion outcomes](results/multipole_inversion_summary.csv) · [CPU gradient timings](results/multipole_cpu_timings.csv)
* **Recovery metrics.** Peak recovery is the ratio of the highest estimated permittivity to the highest true value over the saved coordinates. The original maps give 98.83% for the single-material run and 27.52% for the joint run. The revised maps give 103.40% and 28.28%. The objective histories also start at different losses. The revised pair reproduces in the current 50-iteration cellwise experiment. To identify a saved run, use `examples/summarize_reconstructions.jl path/to/maps --provenance`. [Original map checksums](results/archived_recovery_original.csv) · [Revised map checksums](results/archived_recovery_revised.csv) · [Cellwise controls](results/primary_inversion.csv)
* **Conductivity sign.** On the true support, fitting the two material contrasts at 500 MHz recovers −0.004 S/m with matched poles. Holding the target poles at host values changes the fitted sign to +0.02954 S/m. Adding a 900 MHz band with the poles still fixed gives +0.03162 S/m. The driver for the shared-support fit estimates the pole contrast as well and scores disjoint transmitter locations. [Prescribed-support controls](results/joint_crosstalk_primary.csv)
* **Continuum accuracy.** At 1 GHz, refinement of both grid and time step yielded approximately first-order attenuation convergence for finite Debye poles and second-order convergence for the Ohmic control. For the 7 ps pole the attenuation error fell from 17.1% to 0.543% across seven meshes. The CSV includes the three complex field samples needed to recover each numerical propagation constant. [Plane-wave measurements](results/plane_wave_dispersion.csv)

### Estimating conductivity and dispersion on an inferred support

Five transmitter positions at 100, 500 and 900 MHz supplied the primary training data. Four interleaved transmitter positions provided the held-out traces. The common-support fit varied the geometry and four interior material values. A 500 MHz permittivity inversion using the training data initialized the shape. Noise was drawn independently per gather at 30 dB relative to the scattered signal. The exterior layered medium was known for this comparison. [Acquisition and search regions](results/dispersive_joint_acquisition.csv)

| Case | Eligible cells | True conductivity contrast (S/m) | Estimated contrast (S/m) | Held-out scattered-field relative error |
|---|---:|---:|---:|---:|
| Original window, fixed target poles, inferred geometry | 2,091 | −0.004 | +0.00693 | 0.12996 |
| Original window, four materials | 2,091 | −0.004 | −0.003738 | 0.00396 |
| Original window, four materials, 30 dB | 2,091 | −0.004 | −0.003736 | 0.00396 |
| Full transmitter aperture, four materials | 19,176 | −0.004 | −0.003738 | 0.00396 |
| Off-center asymmetric inclusion, four materials, 30 dB | 357 | +0.007 | +0.006997 | 0.000217 |

The original window is centered on the target. The larger search region spans the transmitter aperture and all dispersive host depths outside the CPML. It uses only acquisition and background information. The inferred support in that test had intersection-over-union 0.9905 with the true support. On the original clean fit, fixing conductivity to the host value and refitting the three other material properties increased the weighted training loss by a factor of 17.05. The profile holds the inferred support fixed. These experiments assume a single compact inclusion with uniform interior properties. [All fits and controls](results/dispersive_joint_results.csv) · [Conductivity profiles](results/dispersive_joint_profiles.csv) · [Aperture localization](results/primary_aperture_four_material_geometry.csv)

To replay the fits on a CPU, extract the saved receiver layouts, material maps, support masks and conductivity profiles into an empty directory. The verifier regenerates the synthetic training and held-out data and recomputes the band errors and conditional conductivity losses from those maps. [Saved models and profiles](results/dispersive_joint_models.zip)

```sh
julia +1.12 --project=. examples/verify_dispersive_joint.jl path/to/extracted/models
```
