# julia --project=. examples/validate_plane_wave.jl [output.csv]
#
# Harmonic bulk propagation in a homogeneous nonmagnetic medium. The continuum
# oracle uses Maxwell's plane-wave equation with the physical Debye susceptibility
# and ohmic conductivity, independent of the discretized material recurrence.
# Debye convention: https://docs.gprmax.com/en/latest/inc_DebyeFit.html
using GPRADFWI, LinearAlgebra

function continuum_wavenumber(omega, eps_inf, strength, tau, sigma)
    # exp(+iωt - ikx), k = β - iα with β and α positive for a passive medium.
    eps_r = eps_inf + sum(strength ./ (1 .+ im .* omega .* tau)) + sigma / (im * omega * eps0)
    return omega * sqrt(mu0 * eps0 * eps_r)
end

function steady_plane_wave!(step!, state, dc, profiles, config, polarization,
                            steps_per_period; max_periods=512, tolerance=1e-10)
    phase = [cispi(-2 * n / steps_per_period) for n in 1:steps_per_period]
    # The three y nodes enforce transverse invariance (d/dy = 0 and Hx = 0)
    # in the production 2D update. Drive the left face. The right face is PEC.
    field = state.Ez
    samples = zeros(steps_per_period, 3)
    previous = zero(samples)
    consecutive = 0
    for period in 1:max_periods
        @inbounds for n in 1:steps_per_period
            step!(state, dc, profiles, config, 0.0, polarization)
            # A four-period raised-cosine turn-on limits startup transients.
            elapsed_periods = (period - 1) + n / steps_per_period
            amplitude = elapsed_periods >= 4 ? 1.0 : (1 - cospi(elapsed_periods/4)) / 2
            field[1,2] = -amplitude * imag(phase[n])
            for i in axes(field,1)
                field[i,1] = field[i,2]
                field[i,3] = field[i,2]
            end
            for r in 1:3
                samples[n,r] = field[config.rx_ix[r],2]
            end
        end
        change_sq = sum(i -> abs2(samples[i] - previous[i]), eachindex(samples))
        energy = sum(abs2, samples)
        cycle_error = energy > 0 ? sqrt(change_sq / energy) : Inf
        consecutive = (period >= 20 && cycle_error < tolerance) ? consecutive + 1 : 0
        if consecutive >= 3
            all(iszero, state.Hx) || error("the transverse invariance of the plane wave was lost")
            phasors = [sum(phase .* view(samples,:,r)) * (2/steps_per_period) for r in 1:3]
            return (; phasors, settled_periods=period, cycle_error)
        end
        previous, samples = samples, previous
    end
    error("plane-wave receiver cycles did not settle in $max_periods periods")
end

function measure_plane_wave(case_name, strengths, times, refinement::Int)
    refinement > 0 || throw(ArgumentError("refinement must be positive"))
    length(strengths) == length(times) > 0 || throw(ArgumentError("one relaxation time per pole is required"))
    frequency, eps_inf, sigma = 1e9, 3.1, 0.016
    omega = 2pi * frequency
    steps_per_period = 48 * refinement
    dx = 0.0125 / refinement
    dt = inv(frequency * steps_per_period)
    nx, ny = 32refinement + 1, 3
    center, stride = 14refinement + 1, 2refinement
    receivers = [center-stride, center, center+stride]
    max_periods = 512
    config = FDTDConfig(nx,ny,dx,dx,dt,steps_per_period*max_periods,CPMLParams(npml=0),
                        SourceConfig(frequency,2,2,0.0),receivers,fill(2,3))
    ei, sg = fill(eps_inf,nx,ny), fill(sigma,nx,ny)
    npoles = length(times)
    if npoles == 1
        state, profiles = GPRADFWI._wave_workspace(config)
        dc = GPRADFWI._forward_coefficients(config,ei,fill(only(strengths),nx,ny),
                                             fill(only(times),nx,ny),sg)
        response = steady_plane_wave!(GPRADFWI._wave_step!, state, dc, profiles,
                                      config, dc, steps_per_period; max_periods)
    else
        deps = cat((fill(d,nx,ny) for d in strengths)...; dims=3)
        tau = cat((fill(t,nx,ny) for t in times)...; dims=3)
        medium = MultiPoleDebyeMedium(deps, tau)
        state, profiles = GPRADFWI._wave_workspace(config, (nx,ny,npoles))
        dc = init_multipole_coeffs(ei, medium, sg, dt, nx, ny)
        response = steady_plane_wave!(GPRADFWI._multipole_step!, state, dc, profiles,
                                      config, GPRADFWI._multipole_polarization(dc),
                                      steps_per_period; max_periods)
    end
    # Both exp(±ikx) satisfy E(x-d)+E(x+d) = 2cos(kd)E(x), so the PEC
    # reflection cancels in this estimator. d is fixed in metres during refinement.
    a, b, c = response.phasors
    abs(b) > sqrt(eps(Float64)) * maximum(abs, response.phasors) ||
        error("the center probe is a standing-wave node")
    distance = stride * dx
    exact = continuum_wavenumber(omega, eps_inf, strengths, times, sigma)
    0 < real(exact) * distance < pi || error("probe spacing aliases the wavenumber")
    measured = acos((a+c)/(2b)) / distance
    beta, alpha = real(measured), -imag(measured)
    exact_beta, exact_alpha = real(exact), -imag(exact)
    return (; case_name, refinement, dx_m=dx, dt_s=dt, frequency_hz=frequency,
              length_m=(nx-1)*dx, probe_center_m=(center-1)*dx, probe_offset_m=distance,
              eps_inf, sigma_S_m=sigma, pole_strengths=join(strengths,'|'),
              relaxation_times_s=join(times,'|'),
              response.settled_periods, response.cycle_error,
              left_re=real(a), left_im=imag(a), center_re=real(b), center_im=imag(b),
              right_re=real(c), right_im=imag(c),
              beta_rad_m=beta, beta_exact_rad_m=exact_beta,
              alpha_neper_m=alpha, alpha_exact_neper_m=exact_alpha,
              beta_rel_error=abs(beta-exact_beta)/exact_beta,
              alpha_rel_error=abs(alpha-exact_alpha)/exact_alpha)
end

plane_wave_cases() = (("ohmic", [0.0], [0.0]),
                      ("resolved", [2.0], [0.22e-9]),
                      ("fast", [2.0], [7e-12]),
                      ("two_pole", [1.6,1.1], [0.22e-9,7e-12]))

function write_plane_wave_results(io, rows)
    println(io, join(keys(first(rows)), ','))
    for row in rows
        all(isfinite, (row.alpha_rel_error,row.beta_rel_error)) || error("nonfinite wavenumber")
        row.alpha_neper_m > 0 && row.beta_rad_m > 0 || error("nonpassive bulk response")
        println(io, join(values(row), ','))
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) <= 1 || error("usage: validate_plane_wave.jl [output.csv]")
    rows = [measure_plane_wave(name, strength, times, r)
            for (name,strength,times) in plane_wave_cases() for r in (1,2,4,8,16,32,64)]
    if isempty(ARGS)
        write_plane_wave_results(stdout, rows)
    else
        open(io -> write_plane_wave_results(io, rows), only(ARGS), "w")
    end
end
