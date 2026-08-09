# API

This page documents the public interface and the internal helpers that have
attached docstrings.

## Physical Constants

```@docs
GPRADFWI.c0
GPRADFWI.eps0
GPRADFWI.mu0
GPRADFWI.eta0
```

## Types

```@docs
DebyeMedium
MultiPoleDebyeMedium
CPMLParams
SourceConfig
FDTDConfig
FWIResult
```

## Configuration And Source Setup

```@docs
create_config
create_source
```

## Forward Modeling

```@docs
run_forward!
run_forward_snapshots
run_forward_multipole!
init_multipole_coeffs
compute_misfit
forward_misfit
multipole_forward_misfit_eps
discrete_debye_susceptibility
```

## Gradient Utilities

```@docs
fd_gradient
ad_gradient
hand_adjoint_gradient
hand_adjoint_store_all_bytes
```

## Inversion Drivers

```@docs
run_fwi
run_fwi_multisource
```

## Internal implementation

```@autodocs
Modules = [GPRADFWI]
Public = false
Order = [:type, :function]
```
