# GPRADFWI.jl Test Report

## Current numerical checks

The suite checks CPML field and memory updates, passive short-pole relaxation,
continuum phase and attenuation under refinement, checkpoint replay, and the
returned models and gradients from heterogeneous shot batches. Componentwise
finite differences also check derivatives with respect to permittivity,
strength, relaxation time and conductivity. The deterministic single-shot
AD/FD directional error on Julia 1.12.7 was `7.664154e-11`.

The Julia 1.12.7 package suite passed 1,049 checks in a fresh Windows checkout.
The separate device suite passed 253 checks on the NVIDIA RTX PRO 4000
Blackwell (Float32 and Float64) and 141 on the Apple GPU (Float32).
The device suites exercise propagation, discrete adjoints, batched inversion
and finite-difference gradients. [Benchmarks and reproduction commands](benchmarks/README.md)

The survey tests independently sum receiver residuals from individual shots
at each supported field precision. The batch objective must reproduce that
Float64 sum to a relative tolerance of `2e-13`. A separate comparison with
the native Float64 solver measures propagation accuracy.

The mixed-frequency Float32 finite-difference test includes a zero-conductivity
cell, compares each parameter block with the Float64 hand adjoint, checks
every derivative sign, and checks a mixed direction against an independent
Float64 forward solve. Each parameter block must agree to a relative error
below 0.002. The mixed direction allows 0.01 because it sums signed
permittivity and conductivity contributions from Float32 coordinate probes.
Float64 coordinate probes retain their original step.

## July 2026 baseline

- Tests passed: **258**.
- Tests failed: **0**.
- Deterministic forward plus AD/FD smoke: passed.
- Smoke directional relative error: `7.664328e-11`.

## Tolerance Justification

- The dispersive-versus-nondispersive trace check requires a difference exceeding 1%. Its tolerance sets the minimum detectable physical change. The CPML and source-update coefficient checks use zero absolute tolerance.
- The smoke experiment accepts an AD/FD directional relative error no larger than `1e-3`. The observed `7.664328e-11` is well inside that bound and resolves the same scalar directional derivative through reverse AD and central finite differences.
- The returned-model consistency regression recomputes the objective from the returned material model and compares it with the last stored loss using `rtol=1e-12` and `atol=1e-12`. This tolerance permits only Float64 evaluation-order noise, not selection of a different optimizer iterate.
- The right and top CPML checks compare each updated magnetic field and memory cell with the discrete curl and the boundary coefficients at its known half-cell position.
- Source-coupling expectations use directly constructed coefficients and independently evaluate `old_P + c2*delta_E`; the chosen values are exactly representable in the regression case.
- Finite-difference and hand-adjoint comparisons use independently computed derivatives. Their numerical tolerances account for finite-difference truncation and floating-point accumulation; they do not permit sign, scale, indexing, or omitted-state-update errors.
- Multipole reduction compares the one-pole multipole and single-pole execution paths under the test's numerical tolerance. The expected equivalence follows from the discrete model reduction, not from copying one output into the other expectation.

## Anti-False-Test Checks

- The CPML regression exercises the field update on both boundaries. Shifting the coefficient index in either strip changes the computed memory and magnetic field and fails its comparison.
- The source regression computes the polarization expectation separately from the source helper. Omitting `c2*delta_E` changes the expected source-cell state and fails the test.
- The instantaneous Debye regression exercises `tau=0` directly, so replacing the explicit limit with a divide-by-zero path or a small positive proxy changes the result.
- Invalid parameter symbols and both short and long packed vectors are rejected. A check that merely prevents out-of-bounds access cannot satisfy all three expectations.
- The optimizer regression recomputes the scalar objective from `eps_inf_est` and compares it with the final history entry. Returning a hidden retained-best model while preserving final-iterate histories is mutation-sensitive and fails this comparison when the iterates differ.
- Callback tests check invocation count, iteration numbers, final loss agreement, and parameter bounds. A callback fired on trial line-search points or exposing a stale model does not satisfy these expectations.
- Central finite differences and the matched hand adjoint are independent of Enzyme's reverse transformation. Agreement therefore does not reduce to comparing an Enzyme result with itself.
- The multipole one-pole comparison executes distinct single-pole and multipole update paths. It detects coefficient, state-accumulation, source-coupling, and receiver-sampling differences between the implementations.

These checks document mutation sensitivity and independent expectations present in the passing suite. No separate exhaustive mutation-testing campaign is claimed.

## Covered Corrections and Extensions

| Area | Regression target |
|------|-------------------|
| CPML | Right/top H half-cell compact indexing |
| Debye source | Coupled electric-field and polarization source increment |
| Debye limit | Instantaneous `tau=0` response |
| Multipole | Independent poles and one-pole reduction |
| Validation | Dimensions, indices, symbols, snapshot uniqueness, exact vector layout |
| Inversion | Sigma diagnostics, final-iterate return, accepted-iterate callback |
| Gradient | Enzyme, central finite differences, matched hand adjoint |
