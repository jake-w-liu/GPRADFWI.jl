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
run_forward_survey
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
checkpoint_schedule
checkpointed_gradient
debye_gradient
hand_adjoint_gradient
hand_adjoint_store_all_bytes
device_gradient
device_survey
```

## Inversion Drivers

```@docs
run_fwi
run_fwi_multisource
run_fwi_multipole
fit_dispersive_inclusion
```

## Internal implementation

```@autodocs
Modules = [GPRADFWI]
Public = false
Order = [:type, :function]
```
