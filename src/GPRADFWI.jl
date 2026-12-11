module GPRADFWI

using LinearAlgebra
using Printf
using Statistics

# ── Constants ──────────────────────────────────────────────────────────
"""
    c0

Speed of light in vacuum in meters per second.
"""
const c0   = 299792458.0        # speed of light [m/s]

"""
    eps0

Vacuum permittivity in farads per meter.
"""
const eps0 = 8.854187817e-12    # vacuum permittivity [F/m]

"""
    mu0

Vacuum permeability in henries per meter.
"""
const mu0  = 4π * 1e-7          # vacuum permeability [H/m]

"""
    eta0

Free-space impedance in ohms.
"""
const eta0 = sqrt(mu0 / eps0)   # free-space impedance [Ω]

export c0, eps0, mu0, eta0

# ── Includes ───────────────────────────────────────────────────────────
include("types.jl")
include("sources.jl")
include("cpml.jl")
include("debye.jl")
include("fdtd.jl")
include("checkpoint.jl")
include("ad_step.jl")
include("optimizer.jl")
include("material_inversion.jl")
include("multipole.jl")
include("hand_adjoint.jl")
include("device.jl")
include("yee3d.jl")
include("inversion.jl")
include("multipole_inversion.jl")
include("inverse3d.jl")
include("ad_step3d.jl")
include("ad3d.jl")

# ── Exports ────────────────────────────────────────────────────────────
export FDTDConfig, DebyeMedium, CPMLParams, SourceConfig
export FWIResult
export create_config, create_source
export run_forward!, run_forward_snapshots, compute_misfit, forward_misfit
export fd_gradient, ad_gradient
export checkpointed_gradient, checkpoint_schedule, debye_gradient, device_gradient, device_survey
export run_forward_survey
export run_fwi, run_fwi_multisource
export MultiPoleDebyeMedium, init_multipole_coeffs
export discrete_debye_susceptibility, run_forward_multipole!
export multipole_forward_misfit_eps
export run_fwi_multipole
export fit_dispersive_inclusion
export hand_adjoint_gradient, hand_adjoint_store_all_bytes
export YeeGrid3D, DebyeModel3D, YeePoint3D, forward3d, forward3d_survey
export gradient3d, ad_gradient3d, run_fwi3d

end # module
