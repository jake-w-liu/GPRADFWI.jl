# Documentation report

## Coverage

| API group | Exported symbols | With docstrings | Listed in `api.md` |
|:--|--:|--:|--:|
| Physical constants | 4 | 4 | 4 |
| Public types | 6 | 6 | 6 |
| Configuration and source setup | 2 | 2 | 2 |
| Forward modeling | 9 | 9 | 9 |
| Gradient utilities | 9 | 9 | 9 |
| Inversion drivers | 4 | 4 | 4 |
| **Total** | **34** | **34** | **34** |

The coverage check filters the package module binding from
`names(GPRADFWI; all=false, imported=false)`, then uses `Base.Docs.hasdoc`
and the canonical `@docs` entries in `docs/src/api.md`.
The API page also renders non-exported docstrings in a separate internal
reference section, so the stricter all-docstrings build remains clean.

## Correctness checks

| Area | Check | Result |
|:--|:--|:--|
| Signatures | Compared displayed signatures with Julia method signatures | Pass |
| Misfit definitions | Checked both single-pole objectives and `compute_misfit` against their function bodies | Pass |
| Keyword defaults | Checked `create_config`, `run_fwi`, and `run_fwi_multisource` against source defaults | Pass |
| Return descriptions | Checked forward-record shapes, snapshot tuples, gradients, and `FWIResult` construction | Pass |
| Executable examples | Ran the single-pole and two-pole `@example` blocks through Documenter | Pass |
| Navigation | Compared `makedocs` page entries with files in `docs/src` | Pass |

Two independent signature spot checks were repeated after the edits:

- `create_config` documents `npml=10` and `nt=0`, matching
  `src/types.jl`.
- `run_fwi_multisource` documents all bounds, regularization coefficients,
  and the callback defaults, matching `src/inversion.jl`.

## Build

```bash
julia +1.12 --startup-file=no --project=docs docs/make.jl
```

Documenter built the manual on Julia 1.12.7 with doctests, tutorial execution
and `checkdocs = :exports`. All 34 exported bindings have docstrings. The
documentation environment resolves the package relative to its own directory.

## Pages

- `index.md`: installation, quick start, entry points, and navigation
- `getting-started.md`: executable single-pole forward model and snapshots
- `advanced.md`: multi-pole model, inversion controls, PlotlySupply workflow,
  and performance guidance
- `user-guide.md`: architecture, update convention, packing, errors, and
  verification commands
- `examples.md`: experiment entry points and reproducibility settings
- `api.md`: complete public API plus internal docstring reference

## July 2026 documentation history

1. The baseline documentation build omitted 26 docstrings; the interrupted
   edits reduced the count to 19. All omitted bindings are now rendered.
2. `makedocs` did not state the export, warning, or doctest policies
   explicitly. All three settings are now fixed in `docs/make.jl`.
3. The `forward_misfit` signature omitted `deps_map` and `sigma_bg` and called
   a half-squared residual an L2 misfit. The signature and definition now
   match the function body.
4. `compute_misfit` called its half-squared residual an L2 norm. Its docstring
   now states the implemented expression.
5. `run_fwi` omitted the callback from its signature and argument list. The
   callback and return contract are now documented.
6. `run_fwi_multisource` omitted bounds, regularization controls, inheritance
   sentinels, and its callback. The complete keyword contract is now present.
7. The manual lacked executable introductory, advanced, and troubleshooting
   pages. The new pages build and their examples run.
8. Documenter output appeared as an untracked directory. `docs/build/` is now
   ignored as generated output.
