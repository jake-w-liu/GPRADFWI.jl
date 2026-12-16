# julia --project=. examples/validate_3d.jl output-directory
#
# Rectangular PEC modes and the normal-incidence Fresnel coefficient are given in D. Staelin, MIT 6.013,
# https://ocw.mit.edu/courses/6-013-electromagnetics-and-applications-spring-2009/MIT6_013S09_chap09.pdf
# Standard staggered Yee fields: https://doi.org/10.1109/TAP.1966.1138693
# Convolutional absorbing boundaries: Roden and Gedney (2000),
# https://onlinelibrary.wiley.com/doi/10.1002/1098-2760%2820001205%2927%3A5%3C334%3A%3AAID-MOP14%3E3.0.CO%3B2-A
using GPRADFWI, LinearAlgebra
include(joinpath(@__DIR__, "provenance.jl"))

const electric_components = (:Ex, :Ey, :Ez)
const magnetic_components = (:Hx, :Hy, :Hz)

# Continuum transverse-mode Maxwell and Debye equations. Time is scaled by
# the vacuum angular frequency so the eigensystem stays well conditioned.
# Q=P/ε₀ and V=curl(H)/(ε₀ωv) give V'=-E and ε∞ E'=V-gE-ΣQ'.
function continuum_cavity_root(k, ei, sigma, strengths, times)
    omega_v = norm(k) / sqrt(mu0*eps0)
    poles = findall(>(0), collect(times))
    ei += sum((strengths[p] for p in eachindex(times) if times[p] == 0); init=0.0)
    A = zeros(2+length(poles), 2+length(poles))
    A[1,1] = -sigma/(eps0*omega_v*ei)
    A[1,2] = 1/ei
    A[2,1] = -1
    for (j,p) in enumerate(poles)
        rate = 1/(omega_v*times[p])
        A[1,1] -= strengths[p]*rate/ei
        A[1,2+j] = rate/ei
        A[2+j,1] = strengths[p]*rate
        A[2+j,2+j] = -rate
    end
    return omega_v * only(filter(z -> imag(z) > 0, eigvals(A)))
end

# Recover the freely evolving complex root from measured field samples. The
# linear recurrence fits all decay modes, including the initial pole transient.
function ringdown_root(signal, dt, stride, order)
    y = signal[1:stride:end]
    b = y[order+1:end]
    X = hcat((y[order+1-j:end-j] for j in 1:order)...)
    coefficients = X \ b
    A = zeros(order,order)
    A[1,:] .= coefficients
    for j in 2:order
        A[j,j-1] = 1
    end
    root = only(filter(z -> imag(z) > 0, eigvals(A)))
    return log(root)/(stride*dt), norm(X*coefficients-b)/norm(b), cond(X)
end

function cavity_measurement(name, ei, sigma, strengths, times, refinement)
    length_m = (0.24, 0.20, 0.17)
    cells = (10,8,7) .* refinement
    dims = cells .+ 1
    spacing = length_m ./ cells
    dt = 0.74 * sqrt(mu0*eps0*ei) / sqrt(sum(h -> inv(h)^2, spacing))
    grid = YeeGrid3D(dims...; spacing, dt, npml=0)
    model = DebyeModel3D(ei,sigma; strengths,relaxation_times=times)
    mode = (1,2,1)
    k = pi .* collect(mode ./ length_m)
    kd = [2sin(k[j]*spacing[j]/2)/spacing[j] for j in 1:3]
    amplitudes = normalize(cross(kd,[1.0,2.0,-1.0]))
    E = ntuple(_ -> zeros(dims), 3)
    H = ntuple(_ -> zeros(dims), 3)
    for edge in 1:3, node in CartesianIndices(dims)
        node[edge] == dims[edge] && continue
        any(a -> a != edge && (node[a] == 1 || node[a] == dims[a]), 1:3) && continue
        value = amplitudes[edge]
        for a in 1:3
            x = (node[a] - 1 + (a == edge ? 0.5 : 0.0)) * spacing[a]
            value *= a == edge ? cos(k[a]*x) : sin(k[a]*x)
        end
        E[edge][node] = value
    end
    exact = continuum_cavity_root(k,ei,sigma,strengths,times)
    period = 2pi / imag(exact)
    nt = ceil(Int, 4period/dt)
    stride = max(1, floor(Int, period/(14dt)))
    node = CartesianIndex(round.(Int, (0.37,0.17,0.31) .* cells) .+ 1)
    receivers = [YeePoint3D(Tuple(node)..., comp) for comp in electric_components]
    weights = [a[node] for a in E]
    traces = forward3d(grid,model,receivers[1],receivers,zeros(nt); initial_fields=(;E,H))
    amplitude = traces * weights / dot(weights,weights)
    measured, residual, fit_condition = ringdown_root([1.0; amplitude],dt,stride,2+count(>(0),times))
    shape_error = norm(traces-amplitude*weights')/norm(traces)
    # Independent closed discrete Yee dispersion for the lossless control.
    yee_omega = 2asin(dt*norm(kd)/(2sqrt(mu0*eps0*ei)))/dt
    return (; material=name, refinement, nx=dims[1], ny=dims[2], nz=dims[3],
            dx_m=spacing[1], dy_m=spacing[2], dz_m=spacing[3], dt_s=dt, nt,
            mode_x=mode[1], mode_y=mode[2], mode_z=mode[3], eps_inf=ei, sigma_S_m=sigma,
            # A material without poles has no pole values: NaN, as for any missing entry.
            strengths=isempty(strengths) ? "NaN" : join(strengths,'|'),
            pole_times_s=isempty(times) ? "NaN" : join(times,'|'), sample_stride=stride,
            omega_rad_s=imag(measured), omega_exact_rad_s=imag(exact),
            decay_per_s=-real(measured), decay_exact_per_s=-real(exact),
            phase_rel_error=abs(imag(measured)/imag(exact)-1),
            decay_rel_error=iszero(real(exact)) ? missing : abs(real(measured)/real(exact)-1),
            lossless_yee_omega_rad_s=iszero(sigma) && isempty(times) ? yee_omega : missing,
            vector_shape_error=shape_error,
            fit_relative_residual=residual, fit_condition)
end

function cavity_materials()
    return ((:lossless, 3.6, 0.0, (), ()), (:ohmic, 3.6, 0.006, (), ()),
            (:one_pole, 3.6, 0.003, (1.7,), (0.19e-9,)),
            (:fast_pole, 3.6, 0.003, (1.7,), (7e-12,)),
            (:two_pole, 3.6, 0.003, (1.2,0.6), (0.14e-9,0.57e-9)))
end

function initial_packet(x, center)
    u = (x-center)/3.5
    return abs(u) >= 4.5 ? 0.0 : (1-2u^2)*exp(-u^2)
end

# A planar vacuum packet travels along the selected positive or negative axis.
# The electric polarization points normal to the two narrow, transverse PEC
# walls. The remaining transverse walls are farther than nt stencil cells from
# the probe, so they cannot enter its discrete domain of dependence.
function planar_trace(grid, model, axis, side, electric, nt, center, receiver_cell, ei, packet)
    dims = size(grid)
    magnetic = 6-axis-electric
    handedness = electric == mod1(axis+1,3) ? 1 : -1
    courant = grid.dt / (grid.spacing[axis]*sqrt(mu0*eps0*ei))
    impedance = sqrt(mu0/(eps0*ei))
    E = ntuple(_ -> zeros(dims), 3)
    H = ntuple(_ -> zeros(dims), 3)
    for node in CartesianIndices(dims)
        x = node[axis]-1
        if node[electric] < dims[electric] && 1 < node[axis] < dims[axis] && 1 < node[magnetic] < dims[magnetic]
            E[electric][node] = packet(x,center)
        end
        if node[axis] < dims[axis] && node[electric] < dims[electric] && 1 < node[magnetic] < dims[magnetic]
            H[magnetic][node] = side*handedness/impedance*packet(x+0.5+side*courant/2,center)
        end
    end
    probe = ntuple(a -> a == axis ? receiver_cell : cld(dims[a],2), 3)
    receiver = YeePoint3D(probe..., electric_components[electric])
    return vec(forward3d(grid,model,receiver,[receiver],zeros(nt); initial_fields=(;E,H)))
end

function normal_incidence_trace(axis, side, electric, width, kappa_max, padding, nt, normal_nodes)
    dims = ntuple(a -> a == axis ? normal_nodes+2padding : a == electric ? 3 : 2nt+5, 3)
    spacing = ntuple(a -> a == axis ? 0.01 : 0.04, 3)
    dt = 0.80 * sqrt(eps0*mu0) * spacing[axis]
    npml = ntuple(a -> a == axis ? width : 0, 3)
    grid = YeeGrid3D(dims...; spacing, dt, npml, kappa_max, alpha_max=0.0)
    middle = (normal_nodes-1) ÷ 2 + padding
    return planar_trace(grid,DebyeModel3D(1.0,0.0),axis,side,electric,nt,
                        middle-side*8,middle+1,1.0,initial_packet)
end

# Independent scalar reduction of the plane-polarized Maxwell equations.
# H is in units of E/η₀ and the Courant factor in the normal direction is 0.8.
function planar_reference(side, nt, normal_nodes)
    n = normal_nodes + 2nt
    probe = (normal_nodes-1)÷2 + nt + 1
    center = probe-1-side*8
    e = [initial_packet(i-1,center) for i in 1:n]
    h = [side*initial_packet(i-0.5+side*0.40,center) for i in 1:n-1]
    samples = zeros(nt)
    for j in 1:nt
        for i in eachindex(h)
            h[i] -= 0.8*(e[i+1]-e[i])
        end
        for i in 2:n-1
            e[i] -= 0.8*(h[i]-h[i-1])
        end
        samples[j] = e[probe]
    end
    return samples
end

function cpml_measurements(axis, side, electric; width=8, normal_nodes=65, kappa_values=(1.0,3.0))
    nt = ceil(Int, (normal_nodes+22)/0.80)
    # Padding by nt cells makes an outer PEC reflection causally impossible.
    reference = normal_incidence_trace(axis,side,electric,0,1.0,nt,nt,normal_nodes)
    planar = planar_reference(side,nt,normal_nodes)
    pec = normal_incidence_trace(axis,side,electric,0,1.0,0,nt,normal_nodes)
    gate = (normal_nodes-2width) ÷ 2
    incident = norm(reference[1:gate])
    reflected_pec = norm(pec[gate+1:end]-reference[gate+1:end])/incident
    return map(kappa_values) do kappa_max
        cpml = normal_incidence_trace(axis,side,electric,width,kappa_max,0,nt,normal_nodes)
        reflected_cpml = norm(cpml[gate+1:end]-reference[gate+1:end])/incident
        (; axis=(:x,:y,:z)[axis], side=side < 0 ? :low : :high,
            polarization=electric_components[electric], normal_nodes, npml=width, nt,
            normal_dx_m=0.01, transverse_dx_m=0.04, reference_padding_cells=nt,
            kappa_max, alpha_max_S_m=0.0, polynomial_order=3, target_reflection=1e-6,
            reference_planar_rel_error=norm(reference-planar)/norm(planar),
            dt_s=0.008sqrt(mu0*eps0), reflected_gate_first_step=gate+1,
            incident_l2=incident, pec_reflected_l2_over_incident=reflected_pec,
            cpml_reflected_l2_over_incident=reflected_cpml,
            cpml_over_pec=reflected_cpml/reflected_pec)
    end
end

# The signed time integral of a Gaussian plane wave returns its zero-frequency
# electric reflection coefficient. Subtracting the homogeneous gather cancels
# the incident field and the small counter-propagating launch transient.
function interface_measurement(target_eps, refinement=1)
    incident_eps, nt = 4.0, 136refinement
    dims = (124refinement+1,3,2nt+5)
    spacing = (0.01,0.04,0.04) ./ refinement
    dt = 0.65spacing[1]*sqrt(mu0*eps0*incident_eps)
    grid = YeeGrid3D(dims...; spacing, dt, npml=0)
    center, receiver, interface = 29refinement, 45refinement+1, 63refinement+1
    gaussian(x,c) = abs(x-c) > 18refinement ? 0.0 : exp(-((x-c)/(4refinement))^2)
    function gather(model)
        return planar_trace(grid,model,1,1,2,nt,center,receiver,incident_eps,gaussian)
    end
    homogeneous = gather(DebyeModel3D(incident_eps,0.0))
    profile = fill(incident_eps,dims)
    profile[interface:end,:,:] .= target_eps
    layers = gather(DebyeModel3D(profile,0.0))
    gate = 50refinement
    incident = dt*sum(homogeneous[1:gate])
    echo = layers[gate+1:end] - homogeneous[gate+1:end]
    reflected = dt*sum(echo)
    measured = reflected/incident
    exact = (sqrt(incident_eps)-sqrt(target_eps))/(sqrt(incident_eps)+sqrt(target_eps))
    frequency = 500e6
    phase = cispi.((-2frequency*dt) .* (1:nt))
    incident_spectrum = sum(phase[1:gate] .* homogeneous[1:gate])
    echo_spectrum = sum(phase[gate+1:end] .* echo)
    spectral_ratio = echo_spectrum/incident_spectrum
    return (; incident_eps, target_eps, refinement, nx=dims[1], ny=dims[2], nz=dims[3], nt,
            dx_m=spacing[1], dy_m=spacing[2], dz_m=spacing[3], dt_s=dt,
            source_center_x_m=center*spacing[1], probe_x_m=(receiver-1)*spacing[1],
            first_target_anchor_x_m=(interface-1)*spacing[1], reflected_gate_first_step=gate+1,
            incident_integral_V_s_m=incident, reflected_integral_V_s_m=reflected,
            signed_reflection=measured, fresnel_reflection=exact, absolute_error=abs(measured-exact),
            frequency_hz=frequency, spectral_ratio_at_probe_re=real(spectral_ratio),
            spectral_ratio_at_probe_im=imag(spectral_ratio), spectral_magnitude=abs(spectral_ratio))
end

function write_physics3d_table(path, rows)
    open(path, "w") do io
        println(io,"# ",provenance())
        println(io,join(keys(first(rows)), ','))
        for row in rows
            println(io,join((ismissing(v) ? "NaN" : string(v) for v in values(row)), ','))
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 || error("usage: validate_3d.jl output-directory")
    out = mkpath(only(ARGS))
    modes = [cavity_measurement(material..., r) for material in cavity_materials() for r in (1,2,4)]
    # κ=1 isolates the CPML convolution; κ=3 is the default profile.
    faces = [row for a in 1:3 for s in (-1,1) for e in (mod1(a+1,3),mod1(a+2,3))
             for row in cpml_measurements(a,s,e)]
    write_physics3d_table(joinpath(out,"physics3d_cavity.csv"),modes)
    write_physics3d_table(joinpath(out,"physics3d_cpml.csv"),faces)
    interfaces = [interface_measurement(e,r) for e in (2.0,4.0,9.0)
                  for r in (e == 4 ? (1,) : (1,2))]
    write_physics3d_table(joinpath(out,"physics3d_interface.csv"),interfaces)
end
