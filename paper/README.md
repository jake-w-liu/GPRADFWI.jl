# Reproducing the article

This folder holds the scripts and the data tables behind the article
*Automatic differentiation for ground-penetrating radar full-waveform inversion
in dispersive media: measured cost and synthetic tests in 2D and 3D*
(Computers & Geosciences, second revision).

| Path | Content |
|---|---|
| `scripts/data_generation/` | `run_all.sh` launches the 2D experiments and gradient checks. `run_3d.sh` runs the 3D inversions and GPU fits. `run_benchmarks.sh` measures time and memory. |
| `scripts/plotting/` | The figure scripts (Julia with PlotlySupply, with their own environment). |
| `scripts/numbers.jl` | Every number quoted in the article, written as LaTeX macros. |
| `data.zip` | The tables that the experiments and benchmarks wrote for the article (without the run logs); `data/previous` holds the 3D timing rows of the package before its AD step (commit 3dc07fc), which the article compares. |
| `../benchmarks/results/` | Three tables that the article also quotes: `resources_3d.csv`, `physics3d_cavity.csv` and `gprmax3d_performance.csv` (see below). |

## Running

Run these commands from `paper/` with Bash 4 or later and Julia 1.13.5 installed through juliaup. To inspect the archived results, extract the tables, install the dependencies and generate the numerical macros and a sample figure.

```sh
unzip data.zip
julia +1.13.5 --startup-file=no --threads=1,4 --project=.. -e 'using Pkg; Pkg.instantiate()'
julia +1.13.5 --startup-file=no --threads=1,4 --project=scripts/plotting -e 'using Pkg; Pkg.instantiate()'
julia +1.13.5 --threads=1,4 --project=.. scripts/numbers.jl
julia +1.13.5 --threads=1,4 --project=scripts/plotting scripts/plotting/fig_primary.jl
```

To repeat the experiments, first extract `data.zip` as above. Use a separate output directory to preserve the archive. The full campaign takes many hours. The GPU stages require CUDA.

```sh
export GPR_DATA="$PWD/fresh"
bash scripts/data_generation/run_all.sh 12
julia +1.13.5 --startup-file=no --threads=1,4 --project=scripts/data_generation/gpu -e 'using Pkg; Pkg.instantiate()'
bash scripts/data_generation/run_3d.sh
export GPR_BENCH_REPEATS=5 GPR_BENCH_CPUS=0,1,2,3,4
bash scripts/data_generation/run_benchmarks.sh
# The current benchmarks cannot regenerate the timings for Enzyme 0.13.129.
cp -R data/bench/archive "$GPR_DATA/bench/"
```

Reuse the archived 3D comparison only when the CPU model and the Julia and Enzyme versions match the new timings. In that case, run `cp -R data/previous "$GPR_DATA/"` from `paper/` and skip the subshell below. To repeat the comparison, use the current benchmark scripts and a separate checkout of `3dc07fc`. The subshell keeps the earlier package settings local to this comparison.

```sh
(
    export GPR_PACKAGE="/path/to/checkout-of-3dc07fc" GPR_BENCH_SCRIPTS="$PWD/../examples" GPR_DATA="$GPR_DATA/previous"
    julia +1.13.5 --startup-file=no --threads=1,4 --project="$GPR_PACKAGE" -e 'using Pkg; Pkg.instantiate()'
    GPR_BENCH_REPEATS=3 bash scripts/data_generation/run_benchmarks.sh cylinder
    GPR_BENCH_REPEATS=1 bash scripts/data_generation/run_benchmarks.sh cylinder_blocks
)
julia +1.13.5 --threads=1,4 --project=.. scripts/numbers.jl
```

In a noise experiment, each seed records both the iteration limit and the number of accepted steps. Generate the full set of seeds in a fresh directory when changing versions or limits. Collecting seeds with different column layouts fails. The summary and the individual seed files must agree.

The launchers write logs and exit codes under `$GPR_DATA/logs`. Each job writes its tables in a temporary directory. A failed job leaves the preceding tables in place. Check the exit status before using them. Run benchmark invocations for the same output directory in sequence. A single invocation can request several stages. The `ad3d` stage checks and joins the four 3D tables. In the 2D launcher, setting `GPR_SMOKE` directs short tests to `$GPR_DATA/smoke`. A nondefault `GPR_MAX_ITER=N` uses `$GPR_DATA/partial/max_iter_N` outside smoke mode.

By default the scripts use this checkout and write tables to `data/`, figures to `figs/` and macros to `out/`. Override these locations with `GPR_PACKAGE`, `GPR_DATA`, `GPR_FIGS` and `GPR_PAPER`. For a package copy without Git metadata, set `GPR_PACKAGE_COMMIT` to its revision. If a GPU experiment uses a different checkout, instantiate its GPU environment first or set `GPR_GPU_PROJECT` to the corresponding environment.

## Interpreting the benchmarks

Choose available logical processors in `GPR_BENCH_CPUS`. The cylinder measurements use five repetitions. Each extruded-grid row times one complete call. The `threads` stage deliberately compares `--threads=1,1` and `--threads=2`. The `record` stage examines the Enzyme record for a single step.
The loop and 3D benchmarks give
the fastest and median times and the median of the within-repetition ratios to
each reference timed in the same process (`paired_over_forward`, `paired_over_hand`).
For the repeated measurements the paper expresses cost in forward solves.
It compares two gradients by dividing their unrounded costs. The 2D comparison
of time steps also uses the hand adjoint as a separate reference. Across runs,
the fastest wall times can have a different order from the paired costs.
The 3D table reports the fastest reference calls across processes. To check
the load for a particular AD row, use its own forward times and
`other_load_processors`. On the extruded grid the paper compares the
single-shot times directly.

The window benchmark times one forward solve and both gradients in each repetition.
It reports the fastest forward solve and the median and range of each gradient's
ratio to its paired forward solve. The rows record the largest observed load from other processes. Compare paired ratios alongside step counts, record sizes and stored states. Resident memory and wall time can vary between runs. Leave `GPR_BENCH_MAX_OTHER_LOAD` unset to run under the current load. The stage `cylinder_together` runs five measuring processes at once,
so the list must name at least five logical processors. Processor binding is available on
Windows and Linux. The figure scripts need network access at export, because
PlotlySupply typesets the mathematics through MathJax. The tables in
`data.zip` were produced on an Intel Core Ultra 7 265K with an NVIDIA RTX PRO
4000. Summary tables record run conditions in comments. Maps and iteration
histories can share the conditions of their corresponding summary. The primary
inversions at commit `9040d74` reproduce the archived 99.51% misfit reduction
and 74.18% target contrast recovery. The AD line search stopped after 184
iterations in that repeat and 179 in the archive. The hand adjoint stopped
after 175 iterations in both. Use the archived histories for the iteration
counts and model differences reported in the article.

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

Run these examples from the repository root to reproduce the three checks in `benchmarks/results/`. Save the output in a separate directory to preserve the archive.

```sh
mkdir -p checks
julia +1.13.5 --threads=1,4 --project=. examples/estimate_3d_resources.jl > checks/resources_3d.csv   # halo exchange and disk traffic
julia +1.13.5 --threads=1,4 --project=. examples/validate_3d.jl checks                                # cavity, CPML and interface checks
julia +1.13.5 --threads=1,4 --project=. examples/benchmark_gprmax3d.jl checks/gprmax3d_performance.csv GPRMAX_PYTHON cpu 1,4 5 standard   # comparison with gprMax 4.0.2
```

The first two reproduce their tables on any machine. The third needs a Python
interpreter with gprMax 4.0.2. The archived table was measured at commit
fabeecc with Julia 1.12.7; the article quotes only its agreement columns.
The 3D solver has changed since, but on the three scenes of the table it
gives receiver traces that are bitwise identical to those of that commit
(Float64 on the processor, one and four threads, a 900 MHz Ricker source),
so the agreement still holds for the current code.

The `joint` group in `run_3d.sh` uses the GPU for the field solves and one default Julia thread for the Enzyme derivatives of the Debye properties at the boundary. It supplies the primary clean, noisy and fixed-pole results, including the fitted model and the history of the free fit. The numerical macros require those files. After regenerating a scene, rerun its CPU check before combining scores. Each replay records the identity of its inputs. Recheck older scenes too if the saved replay lacks an input hash. The `width` column of the object histories measures the transition width in x cells. The history records the training loss at each stage. The profiles also report losses recomputed on the CPU. The asymmetric scene and the `properties` and `properties_noisy` jobs of `exp_crosstalk.jl` provide additional checks.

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
