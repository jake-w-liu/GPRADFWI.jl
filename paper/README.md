# Reproducing the article

This folder holds the scripts and the data tables behind the article
*Automatic differentiation for ground-penetrating radar full-waveform inversion
in dispersive media: measured cost and synthetic tests in 2D and 3D*
(Computers & Geosciences, second revision).

The archived experiments used [solver revision a9104aa](https://github.com/jake-w-liu/GPRADFWI.jl/commit/a9104aa771e0b6f12d1fee417f6f9bb5db8b0b34).
Use the checkout containing the archive for the numerical summaries. Its
reporting script checks the accepted step counts of the damping experiments
against the optimization histories. Both runs stopped before the common
limit of 300 iterations.

| Path | Content |
|---|---|
| `scripts/data_generation/` | `run_all.sh` launches the 2D experiments and gradient checks. `run_3d.sh` runs the 3D inversions and GPU fits. `run_validation.sh` runs the 3D checks of the solver and the comparison with gprMax 4.0.2. `run_benchmarks.sh` estimates instruction counts and storage for the article. |
| `scripts/plotting/` | The figure scripts (Julia with PlotlySupply, with their own environment). |
| `scripts/numbers.jl` | Every number quoted in the article, written as LaTeX macros. It reads only tables that name one clean commit of this package. |
| `data.zip` | The tables that the experiments, checks and benchmarks wrote for the article (without the run logs). |

## Running

Run these commands from `paper/` with Bash 4 or later and Julia 1.13.5 installed through juliaup. To inspect the archived results, extract the tables, install the dependencies and generate the numerical macros and a sample figure.

```sh
unzip data.zip
julia +1.13.5 --startup-file=no --threads=1,4 --project=.. -e 'using Pkg; Pkg.instantiate()'
julia +1.13.5 --startup-file=no --threads=1,4 --project=scripts/plotting -e 'using Pkg; Pkg.instantiate()'
julia +1.13.5 --threads=1,4 --project=.. scripts/numbers.jl
julia +1.13.5 --threads=1,4 --project=scripts/plotting scripts/plotting/fig_primary.jl
```

To repeat the experiments, install the dependencies as above. Use a separate output directory to preserve the archive. The full campaign takes many hours. The GPU stages require CUDA.

```sh
export GPR_DATA="$PWD/fresh"
bash scripts/data_generation/run_all.sh 12
julia +1.13.5 --startup-file=no --threads=1,4 --project=scripts/data_generation/gpu -e 'using Pkg; Pkg.instantiate()'
bash scripts/data_generation/run_3d.sh
GPRMAX_PYTHON=/path/to/python bash scripts/data_generation/run_validation.sh
bash scripts/data_generation/run_benchmarks.sh
julia +1.13.5 --threads=1,4 --project=.. scripts/numbers.jl
```

Run every stage with a single clean checkout. The numerical summaries check for a common Julia version, Enzyme
version, processor and package revision. In a Git checkout they also compare
the solver, examples, environment and experiment sources with that revision.
Keep the Git history to verify the archived results against their sources.
For a source download of this release without Git metadata, extract the
article data and set `GPR_PACKAGE_COMMIT=a9104aa` in the environment
before running `scripts/numbers.jl`. This is the exact solver identifier
recorded in the tables. It lets the script count the source lines and bytes
in the downloaded copy. The script cannot check ancestry or local changes
without the Git history.

In a noise experiment, each seed records both the iteration limit and the number of accepted steps. Generate the full set of seeds in a fresh directory when changing versions or limits. Collecting seeds with different column layouts fails. The summary and the individual seed files must agree.

The launchers write logs and exit codes under `$GPR_DATA/logs`. Each job writes its tables in a temporary directory. A failed job leaves the preceding tables in place. Check the exit status before using them. Run benchmark invocations for the same output directory in sequence. A single invocation can request several stages. The `ad3d` stage checks and joins the four 3D tables. In the 2D launcher, setting `GPR_SMOKE` directs short tests to `$GPR_DATA/smoke`. A nondefault `GPR_MAX_ITER=N` uses `$GPR_DATA/partial/max_iter_N` outside smoke mode.

By default the scripts use this checkout and write tables to `data/`, figures to `figs/` and macros to `out/`. Override these locations with `GPR_PACKAGE`, `GPR_DATA`, `GPR_FIGS` and `GPR_PAPER`. For new experiments without Git metadata, set `GPR_PACKAGE_COMMIT` to the revision of the solver you are running. If a GPU experiment uses a different checkout, instantiate its GPU environment first or set `GPR_GPU_PROJECT` to the corresponding environment.

## Interpreting the benchmarks

The cost tables estimate user-mode instructions on one computing thread.
They measure work for a given build and processor. They do not measure
elapsed time or parallel speedup. Run independent stages side by side
with `GPR_COUNT_JOBS` (default 4). The counter uses the x86-64 trap flag
(`examples/instruction_count.jl` and `examples/icount/icount.c`). It needs
a C compiler. Set `GPR_CC` to override `gcc` on Windows or `cc` on Linux.
On Windows a call to the system memory allocator counts as one instruction.

For repeated steps we reuse a count once consecutive instances agree.
If the first instance differs, three subsequent counts must agree. For
reverse blocks of two or more steps we fit a line in the number of steps
using lengths two and four. We check the prediction at three steps with
relative tolerance `1e-4`. A one-step remainder is counted directly.
Use `GPR_COUNT_PREDICT=0` to count every step and block directly. The 3D stages
calibrate each combination of problem, stencil and active properties on
the first 12 steps. The short check cannot bound extrapolation error.
The article also compares two independent counts for the 2D window
gradient and the slopes of independent full-grid calibrations.

The `held_bytes` estimate adds allocations outside the reverse blocks to
the largest allocation total of any one such block. It assumes that the
sweep can reuse storage between blocks. It can differ from peak resident
memory. In addition to Julia's allocation counts, `examples/memory_count.jl`
and `examples/icount/memtrace.c` use processor debug registers to trace the
allocations made by compiled code. This measurement requires x86-64 Windows.

The `cylinder_native` stage differentiates a full-grid reference stencil
(`examples/native_step3d.jl`) on the schedules of `cylinder_blocks`. The
reference and optimized kernels differ in traversal order. The `threads`
stage compares one and two default threads. The `record` stage measures
the storage that Enzyme needs to reverse one step.

The figure scripts need network access at export, because PlotlySupply typesets the mathematics through
MathJax. The tables in `data.zip` were produced on an Intel Core Ultra 7 265K with an NVIDIA RTX PRO
4000. Every table names the code that produced it. Its first comment line gives the versions of Julia,
Enzyme and the package, the package commit and the processor (`examples/provenance.jl`); the gradient
table carries the commit in a column, and each run of the dispersive study writes a provenance table
beside its results. The experiments disable fast-math in Enzyme.
When comparing repeat runs, keep the hardware, compiler, backend, thread
counts and input parameters fixed.

To run all Julia checks from `paper/`, extract the archive and instantiate
the solver and plotting environments as above. Run each test in a new
process. The figure tests use the plotting environment. The checks read
the selected tables and write test outputs in temporary directories.

```sh
(
    set -e
    export GPR_DATA="$PWD/data"
    unset GPR_SMOKE GPR_MAX_ITER
    for test in scripts/tests/*.jl; do
        case "${test##*/}" in
            test_noise_reference.jl|test_primary_profiles.jl|test_target_outlines.jl) envdir=scripts/plotting ;;
            *) envdir=.. ;;
        esac
        julia +1.13.5 --startup-file=no --threads=1,4 --project="$envdir" "$test"
    done
)
```

`run_validation.sh` writes the 3D checks to `$GPR_DATA/validation`: the
cavity, CPML and interface tables of `validate_3d.jl`, the memory, halo and
disk-traffic estimates of `estimate_3d_resources.jl`, and the comparison with
gprMax 4.0.2 of `benchmark_gprmax3d.jl` on the processor and the GPU. For the
comparison, `GPRMAX_PYTHON` names a Python interpreter with gprMax 4.0.2 and
PyCUDA, and the CUDA compiler with its host compiler must be on the PATH. The
article quotes the agreement columns of the comparison.

In `resources_3d.csv`, a segment length equal to `nt` denotes one level of
checkpointing. Omit `segment_size` or pass `nothing` for these rows. An
explicit segment length requests two levels and must be a multiple of
`block_size`.

The `joint` group in `run_3d.sh` uses the GPU for the field solves and one default Julia thread for the Enzyme derivatives of the Debye properties at the boundary. It supplies the primary clean, noisy and fixed-pole results, including the fitted model and the history of the free fit. The numerical macros require those files. After regenerating a scene, rerun its CPU check before combining scores. Each replay records the identity of its inputs. The `width` column of the object histories measures the transition width in x cells. The history records the training loss at each stage. The profiles also report losses recomputed on the CPU. The asymmetric scene and the `properties` and `properties_noisy` jobs of `exp_crosstalk.jl` provide additional checks.

For the two scenes produced by the `joint` stage, run the following from
`paper/` with `GPR_DATA` pointing to a fresh campaign. Keep the replay
outputs separate from the extracted article archive.

```sh
(
    set -e
    dir="${GPR_DATA:?set GPR_DATA to the fresh campaign}/dispersive_joint"
    for step in primary asymmetric aggregate; do
        julia +1.13.5 --startup-file=no --threads=1,4 --project=.. ../examples/verify_dispersive_joint.jl "$dir" "$step"
    done
)
```
