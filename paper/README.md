# Reproducing the article

This folder holds the scripts and the data tables behind the article
*Automatic differentiation for ground-penetrating radar full-waveform inversion
in dispersive media: measured cost and synthetic tests in 2D and 3D*
(Computers & Geosciences, second revision).

| Path | Content |
|---|---|
| `scripts/data_generation/` | The inversion experiments (`exp_*.jl`) and three launchers: `run_all.sh` (2D inversions), `run_3d.sh` (3D inversions and GPU fits) and `run_benchmarks.sh` (timing and memory tables). |
| `scripts/plotting/` | The figure scripts (Julia with PlotlySupply, with their own environment). |
| `scripts/numbers.jl` | Every number quoted in the article, written as LaTeX macros. |
| `data.zip` | The tables that the experiments and benchmarks wrote for the article. |

## Running

From this folder, with Julia 1.13 installed through juliaup (the launchers call
`julia +1.13`):

```sh
unzip data.zip                              # creates data/
export GPR_PACKAGE="$(cd .. && pwd)"        # this repository
export GPR_FIGS="$PWD/figs" GPR_PAPER="$PWD/out"
mkdir -p figs out
julia +1.13 --project=scripts/plotting -e 'using Pkg; Pkg.instantiate()'
julia +1.13 --project=scripts/plotting scripts/plotting/fig_primary.jl   # one figure from the tables
julia +1.13 scripts/numbers.jl                                           # the quoted numbers, in out/numbers.tex
bash scripts/data_generation/run_all.sh 12   # the 2D inversions, twelve at a time (many hours)
julia +1.13 --project=scripts/data_generation/gpu -e 'using Pkg; Pkg.instantiate()'   # the package and CUDA.jl
bash scripts/data_generation/run_3d.sh       # 3D inversions and fits; the GPU runs use scripts/data_generation/gpu
GPR_BENCH_CPUS=0,1,2,3,4 bash scripts/data_generation/run_benchmarks.sh   # timing tables; five idle cores
```

The experiments write to `data/` next to `scripts/` (or to `GPR_DATA`, which
the launchers, the figure scripts and `numbers.jl` also read), the figures to
`GPR_FIGS` and the macros to `GPR_PAPER`. The benchmarks bind every measuring process to
one of the logical processors in `GPR_BENCH_CPUS`. They wait for an idle
machine before every measurement, record in each row how many processors the
rest of the machine kept busy, and measure a row again when that number
exceeded `GPR_BENCH_MAX_OTHER_LOAD` (0.5 by default); on a machine that is
never idle they therefore do not finish. The stage `cylinder` runs five
measuring processes at once, so the list must name at least five logical
processors; the binding is implemented for Windows and Linux. The figure scripts need network access at export, because
PlotlySupply typesets the mathematics through MathJax. The tables in
`data.zip` were produced on an Intel Core Ultra 7 265K with an NVIDIA RTX PRO
4000; the comment line of each table records its conditions.
