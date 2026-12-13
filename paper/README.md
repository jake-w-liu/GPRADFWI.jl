# Reproducing the article

This folder holds the scripts and the data tables behind the article
*Automatic differentiation for ground-penetrating radar full-waveform inversion
in dispersive media: measured cost and synthetic tests in 2D and 3D*
(Computers & Geosciences, second revision).

| Path | Content |
|---|---|
| `scripts/data_generation/` | The experiments (`exp_*.jl`) and three launchers: `run_all.sh` (2D inversions, gradient checks, the band of the noise and the arrival of the interface reflection), `run_3d.sh` (3D inversions and GPU fits) and `run_benchmarks.sh` (timing and memory tables; its stages `window`, `threads` and `record` run `exp_window_cost.jl`, the two gradients for the inversion window and for the whole subsurface, `exp_threads.jl`, the AD gradient with one and with two default threads, and `exp_enzyme_record.jl`, Enzyme's record of one step). |
| `scripts/plotting/` | The figure scripts (Julia with PlotlySupply, with their own environment). |
| `scripts/numbers.jl` | Every number quoted in the article, written as LaTeX macros. |
| `data.zip` | The tables that the experiments and benchmarks wrote for the article (without the run logs); `data/previous` holds the 3D timing rows of the package before its AD step (commit 3dc07fc), which the article compares. |
| `../benchmarks/results/` | Three tables that the article also quotes: `resources_3d.csv`, `physics3d_cavity.csv` and `gprmax3d_performance.csv` (see below). |

## Running

From this folder, with Julia 1.13.5 installed through juliaup (the launchers
call `julia +1.13.5`; `GPR_JULIA` names another channel):

```sh
unzip data.zip                              # creates data/
julia +1.13.5 --project=scripts/plotting -e 'using Pkg; Pkg.instantiate()'
julia +1.13.5 --project=scripts/plotting scripts/plotting/fig_primary.jl   # one figure from the tables
julia +1.13.5 scripts/numbers.jl                                           # the quoted numbers, in out/numbers.tex
bash scripts/data_generation/run_all.sh 12   # the 2D inversions, twelve at a time (many hours)
julia +1.13.5 --project=scripts/data_generation/gpu -e 'using Pkg; Pkg.instantiate()'   # the package and CUDA.jl
bash scripts/data_generation/run_3d.sh       # 3D inversions and fits; the GPU runs use scripts/data_generation/gpu
GPR_BENCH_REPEATS=5 GPR_BENCH_CPUS=0,1,2,3,4 bash scripts/data_generation/run_benchmarks.sh   # timing and memory tables
# The 3D rows of the package before its AD step: the benchmark scripts of this commit measure a checkout of 3dc07fc.
export GPR_PACKAGE="/path/to/checkout-of-3dc07fc" GPR_BENCH_SCRIPTS="$PWD/../examples" GPR_DATA=data/previous
GPR_BENCH_REPEATS=3 bash scripts/data_generation/run_benchmarks.sh cylinder
GPR_BENCH_REPEATS=1 bash scripts/data_generation/run_benchmarks.sh cylinder_blocks
```

The scripts use the package of this repository, write the experiments to
`data/` next to `scripts/`, the figures to `figs/` and the macros to `out/`;
`GPR_PACKAGE`, `GPR_DATA`, `GPR_FIGS` and `GPR_PAPER` name other places; a package copy
that is not a git repository names its commit in `GPR_PACKAGE_COMMIT`. The benchmark
launcher assigns processors from `GPR_BENCH_CPUS`. The loop and 3D benchmarks give
the fastest and median times and the median of the within-repetition ratios to
each reference timed in the same process (`paired_over_forward`, `paired_over_hand`).
The window benchmark times one forward solve and both gradients in each repetition.
It reports the fastest forward solve and the median and range of each gradient's
ratio to its paired forward solve. The timing rows record the largest number of processors
that the rest of the machine kept busy during the timed calls of each row; the counts that do not depend on the load (steps, record
bytes, stored states, memory) are written next to the times. No call waits for an idle
machine; `GPR_BENCH_MAX_OTHER_LOAD=<x>` optionally makes each timed call wait for a quiet
machine and repeats a call during which more than x processors were busy. The stage `cylinder_together` runs five measuring processes at once,
so the list must name at least five logical processors; the binding is implemented for
Windows and Linux. The figure scripts need network access at export, because
PlotlySupply typesets the mathematics through MathJax. The tables in
`data.zip` were produced on an Intel Core Ultra 7 265K with an NVIDIA RTX PRO
4000. Summary tables record run conditions in comments. Maps and iteration
histories can share the conditions of their corresponding summary.

Three tables of the article are kept in `../benchmarks/results` and come from
example scripts of the package, run from the repository root:

```sh
julia +1.13.5 --project=. examples/estimate_3d_resources.jl > benchmarks/results/resources_3d.csv   # halo exchange and disk traffic
julia +1.13.5 --project=. examples/validate_3d.jl benchmarks/results                                # cavity, CPML and interface checks
julia +1.13.5 --project=. examples/benchmark_gprmax3d.jl OUT.csv GPRMAX_PYTHON cpu 1,4 5 standard   # comparison with gprMax 4.0.2
```

The first two reproduce their tables on any machine. The third needs a Python
interpreter with gprMax 4.0.2. The archived table was measured at commit
fabeecc with Julia 1.12.7; the article quotes only its agreement columns.
The 3D solver has changed since, but on the three scenes of the table it
gives receiver traces that are bitwise identical to those of that commit
(Float64 on the processor, one and four threads, a 900 MHz Ricker source),
so the agreement still holds for the current code.

Two parts of the launchers produce tables that no number of the article
uses: the runs `properties` and `properties_noisy` of `exp_crosstalk.jl` in
`run_all.sh` (the fit of all four properties on the true support), and the
stage `joint` of `run_3d.sh` (an asymmetric scene and support controls).
They are kept as further checks of the reported results.
