# Reproducing the article

This folder holds the scripts and the data tables behind the article
*Automatic differentiation for ground-penetrating radar full-waveform inversion
in dispersive media: measured cost and synthetic tests in 2D and 3D*
(Computers & Geosciences, second revision).

| Path | Content |
|---|---|
| `scripts/data_generation/` | `run_all.sh` launches the 2D experiments and gradient checks. `run_3d.sh` runs the 3D inversions and GPU fits. `run_validation.sh` runs the 3D checks of the solver and the comparison with gprMax 4.0.2. `run_benchmarks.sh` counts the instructions and the bytes of every cost and memory in the article. |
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

To repeat the experiments, first extract `data.zip` as above. Use a separate output directory to preserve the archive. The full campaign takes many hours. The GPU stages require CUDA.

```sh
export GPR_DATA="$PWD/fresh"
bash scripts/data_generation/run_all.sh 12
julia +1.13.5 --startup-file=no --threads=1,4 --project=scripts/data_generation/gpu -e 'using Pkg; Pkg.instantiate()'
bash scripts/data_generation/run_3d.sh
GPRMAX_PYTHON=/path/to/python bash scripts/data_generation/run_validation.sh
bash scripts/data_generation/run_benchmarks.sh
julia +1.13.5 --threads=1,4 --project=.. scripts/numbers.jl
```

Run every stage with the same clean checkout: each table records the commit of the package, and `numbers.jl` stops if two tables name different commits or one names uncommitted changes.

In a noise experiment, each seed records both the iteration limit and the number of accepted steps. Generate the full set of seeds in a fresh directory when changing versions or limits. Collecting seeds with different column layouts fails. The summary and the individual seed files must agree.

The launchers write logs and exit codes under `$GPR_DATA/logs`. Each job writes its tables in a temporary directory. A failed job leaves the preceding tables in place. Check the exit status before using them. Run benchmark invocations for the same output directory in sequence. A single invocation can request several stages. The `ad3d` stage checks and joins the four 3D tables. In the 2D launcher, setting `GPR_SMOKE` directs short tests to `$GPR_DATA/smoke`. A nondefault `GPR_MAX_ITER=N` uses `$GPR_DATA/partial/max_iter_N` outside smoke mode.

By default the scripts use this checkout and write tables to `data/`, figures to `figs/` and macros to `out/`. Override these locations with `GPR_PACKAGE`, `GPR_DATA`, `GPR_FIGS` and `GPR_PAPER`. For a package copy without Git metadata, set `GPR_PACKAGE_COMMIT` to its revision. If a GPU experiment uses a different checkout, instantiate its GPU environment first or set `GPR_GPU_PROJECT` to the corresponding environment.

## Interpreting the benchmarks

Every cost in the benchmark tables is a count of the instructions that the computing thread executes, and
every memory is a count of allocated bytes. Neither depends on the load of the machine, so the stages may
run on a busy machine and their processes side by side (`GPR_COUNT_JOBS`, default 4). The instruction
counter (`examples/instruction_count.jl` with `examples/icount/icount.c`) sets the trap flag of the
thread, so that the processor traps after every instruction; it needs a C compiler (`GPR_CC`, by default
`gcc` on Windows and `cc` on Linux) and an x86-64 processor. The repeated parts of a solve, such as time
steps, are counted in full until two consecutive instances agree (three after a first instance that
differs); the later instances add that count. The blocks of a reverse sweep are not stepped through: a
block of B >= 2 steps executes a + bB instructions, with a and b counted on blocks of 2 and 4 steps of the
same gradient and checked on 3 (`GPR_COUNT_PREDICT=0` steps through every block). The 3D tables count the
three lengths once for all rows of the same step and unknowns, on the first 12 steps of the record: in
parallel processes for the AD step, and in one process for the forward step as it stands, whose counts
differ between processes by up to 5e-3 on the small grid. On Windows a call of the memory allocator counts as one instruction, because
the allocator places blocks at random and its own instructions differ from call to call. A count depends
on the instruction set, because Julia compiles for the processor it runs on. The memory columns
(`examples/memory_count.jl` with `examples/icount/memtrace.c`, Windows only) add to Julia's count of
allocated bytes the blocks that the code generated by Enzyme allocates with malloc and realloc, which
debug registers trace; `held_bytes` is what a call allocates outside its reverse-mode blocks plus the
largest block. The `cylinder_native` stage differentiates the time step of the forward solver as it
stands (`examples/native_step3d.jl`) with the schedules of `cylinder_blocks`. The `threads` stage
compares one and two default threads, and the `record` stage measures Enzyme's record of a step.

The figure scripts need network access at export, because PlotlySupply typesets the mathematics through
MathJax. The tables in `data.zip` were produced on an Intel Core Ultra 7 265K with an NVIDIA RTX PRO
4000. Every table names the code that produced it. Its first comment line gives the versions of Julia,
Enzyme and the package, the package commit and the processor (`examples/provenance.jl`); the gradient
table carries the commit in a column, and each run of the dispersive study writes a provenance table
beside its results. Enzyme runs without fast-math, so that gradients and inversions repeat bit for bit on
the same hardware, on the processor and on the GPU.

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
