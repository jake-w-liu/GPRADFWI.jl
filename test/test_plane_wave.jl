module TestPlaneWave
using Test, GPRADFWI
include(joinpath(@__DIR__, "..", "examples", "validate_plane_wave.jl"))

@testset "Propagated phase and attenuation vs continuum Maxwell–Debye" begin
    # Independent, real-valued expressions for the lossy nondispersive root.
    omega, ei, sigma = 2pi*1e9, 3.1, 0.016
    loss = sigma / (omega*eps0)
    beta = omega * sqrt(mu0*eps0 * (hypot(ei,loss) + ei) / 2)
    alpha = omega*mu0*sigma / (2beta)
    @test continuum_wavenumber(omega, ei, [0.0], [0.0], sigma) ≈ beta-im*alpha rtol=5e-15

    for (name, strength, times) in plane_wave_cases()
        coarse = measure_plane_wave(name,strength,times,4)
        fine = measure_plane_wave(name,strength,times,16)
        @test fine.alpha_neper_m > 0
        @test fine.beta_rad_m > 0
        # Joint mesh/time refinement by 4. Yee with centered ohmic current is
        # second order. The held-end electric drive of each Debye pole gives
        # first-order time accuracy; the allowance includes spatial error.
        min_order = name == "ohmic" ? 1.9 : 0.8
        @test log(coarse.beta_rel_error / fine.beta_rel_error) / log(4) > min_order
        @test log(coarse.alpha_rel_error / fine.alpha_rel_error) / log(4) > min_order
        @test max(coarse.cycle_error, fine.cycle_error) < 1e-10
    end
end
end
