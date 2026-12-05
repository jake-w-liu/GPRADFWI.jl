# Examples

The package ships with manuscript-oriented example scripts under `GPRADFWI.jl/examples/`. They double as the quickest way to understand the intended workflow.

## Core validation scripts

- `validate_forward.jl`: forward-model checks, B-scan generation, and field snapshots
- `validate_gradients.jl`: AD-versus-finite-difference gradient verification
- `run_hand_adjoint_baseline.jl` compares AD, a hand reverse, and finite differences on a small nondispersive fixed-edge model.
- `run_revision_validations.jl`: reduced full-physics AD-versus-FD comparator

## Inversion scripts

- `run_fwi_large_domain.jl`: main multi-source dispersive inversion
- `run_fwi_nondispersive.jl`: non-dispersive comparator
- `run_fwi_nondispersive_eps_s.jl`: static-permittivity non-dispersive comparator
- `run_fwi_two_anomaly.jl`: two-target reconstruction study
- `run_fwi_noisy_multiseed.jl`: noise-robustness study
- `run_fwi_uncertainty.jl`: prior-misspecification stress tests
- `run_fwi_joint.jl`: joint permittivity-conductivity inversion
- `run_fwi_joint_mitigation.jl`: conductivity damping mitigation

The following examples compare material estimates and predictions against
known synthetic controls.

- `run_primary_background.jl` estimates a layered host with four transmitters and evaluates the host prediction at a fifth.
- `run_multipole_inversion.jl` fits a double-pole survey with incorrect and estimated backgrounds.
- `run_survey_inversions.jl` compares single-material, unscaled joint and physically scaled joint field inversions.
- `analyze_joint_crosstalk.jl` measures the conductivity bias from omitted pole contrasts on a prescribed target support.
- `run_dispersive_joint.jl` fits the inclusion support and material parameters and evaluates predictions at held-out transmitters.
- `validate_plane_wave.jl` measures phase and attenuation under grid and time refinement against continuum Maxwell–Debye propagation.
- `benchmark_gradients.jl` and `benchmark_device.jl` measure matched CPU and device survey gradients.

## Typical use

1. Build an `FDTDConfig` with `create_config`.
2. Generate the source time series with `create_source`.
3. Create material maps for `eps_inf`, `deps`, `tau`, and `sigma`.
4. Run `run_forward!` to simulate receiver data.
5. Define an inversion mask and choose `:eps_inf`, `:sigma`, or `:both`.
6. Use `run_fwi_multisource` for the field inversion. Compare its gradient with a directional finite difference on a representative model.

## Reproducibility notes

- Data and figure scripts accept `GPR_DATADIR` and `GPR_FIGDIR` when their
  outputs should live outside the default parent-repository directories.
- Large examples are computationally expensive; start with the validation scripts before running the full inversion studies.
- The package tests remain the fastest automated check for basic correctness:

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
```

## Build this documentation

```bash
julia --project=docs docs/make.jl
```
