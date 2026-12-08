module TestPhysics3D
using Test, GPRADFWI, LinearAlgebra
import KernelAbstractions as KA
include(joinpath(@__DIR__, "..", "examples", "validate_3d.jl"))

# C has one row per positively oriented Yee face and one column per edge.
# Each edge contributes to exactly four face circulations. C' C determines
# the second electric sample from an impulsive current, independent of time
# stepping or any material-coefficient routines in the solver.
function incidence_column(component, node, h)
    col = Dict{Tuple{Int,CartesianIndex{3}},Float64}()
    basis = CartesianIndex.(((1,0,0),(0,1,0),(0,0,1)))
    for axis in 1:3
        component == axis && continue
        direction = 6-axis-component
        orientation = mod1(axis+1,3) == direction ? 1 : -1
        col[(axis,node-basis[direction])] = orientation/h[direction]
        col[(axis,node)] = -orientation/h[direction]
    end
    return col
end

@testset "Signed edge-face incidence and current normalization on spacing $h" for h in ((0.01,0.01,0.01), (0.010,0.017,0.023))
    dims = (9,8,7)
    dt = 0.72sqrt(eps0*mu0) / sqrt(sum(x -> inv(x)^2, h))
    grid = YeeGrid3D(dims...; spacing=h, dt, npml=0)
    e = [2.0+0.11i+0.07j+0.03k for i in 1:dims[1], j in 1:dims[2], k in 1:dims[3]]
    sigma = [0.0004(i+j+2k) for i in 1:dims[1], j in 1:dims[2], k in 1:dims[3]]
    model = DebyeModel3D(e,sigma)
    anchor = CartesianIndex(5,4,4)
    nodes = vec(collect(CartesianIndices((4:6,3:5,3:5))))
    sensors = [YeePoint3D(Tuple(node)...,component) for node in nodes
               for component in (electric_components...,magnetic_components...)]
    impulse = 1.7e-9
    for a in 1:3
        source = YeePoint3D(Tuple(anchor)...,electric_components[a])
        source_column = incidence_column(a,anchor,h)
        first_E = -dt * impulse / (prod(h)*(eps0*e[anchor]+sigma[anchor]*dt/2))
        expected = zeros(2,length(sensors))
        for (j,node) in enumerate(nodes), b in 1:3
            Echannel, Hchannel = 6(j-1)+b, 6(j-1)+3+b
            prior = b == a && node == anchor ? first_E : 0.0
            M = eps0*e[node] + sigma[node]*dt/2
            G = sum(v*get(source_column,face,0.0) for (face,v) in incidence_column(b,node,h))
            expected[1,Echannel] = prior
            expected[2,Echannel] = (eps0*e[node]-sigma[node]*dt/2)/M*prior - dt^2/(mu0*M)*G*first_E
            expected[2,Hchannel] = -dt/mu0*get(source_column,(b,node),0.0)*first_E
        end
        for backend in (nothing,KA.CPU())
            data = forward3d(grid,model,source,sensors,[impulse,0.0]; backend)
            for axis in 1:6
                indices = axis:6:length(sensors)
                @test data[:,indices] ≈ expected[:,indices] rtol=8e-13 atol=1e-16*abs(first_E)
            end
        end
    end
end

@testset "Rectangular-grid three-dimensional material CFL and reciprocal dipoles" begin
    dims = (11,10,9)
    h = (0.016,0.012,0.010)
    eps_r = 2.6
    limit = sqrt(eps0*mu0*eps_r) / sqrt(sum(x -> inv(x)^2, h))
    a = YeePoint3D(4,4,4,:Ex)
    b = YeePoint3D(6,6,5,:Ey)
    c = YeePoint3D(7,5,6,:Ez)
    uniform = DebyeModel3D(eps_r,0.0)
    pulse = [1e-10,-1.6e-10,0.6e-10,zeros(40)...]
    valid = YeeGrid3D(dims...; spacing=h, dt=0.995limit, npml=0)
    @test all(isfinite,forward3d(valid,uniform,a,[b],pulse))
    @test_throws DomainError begin
        unstable = YeeGrid3D(dims...; spacing=h, dt=1.005limit, npml=0)
        forward3d(unstable,uniform,a,[b],pulse)
    end
    e = [2.7+0.03i+0.08k for i in 1:dims[1], j in 1:dims[2], k in 1:dims[3]]
    s = [0.002+0.0005j for i in 1:dims[1], j in 1:dims[2], k in 1:dims[3]]
    d1 = [0.5+0.05i+0.09j for i in 1:dims[1], j in 1:dims[2], k in 1:dims[3]]
    model = DebyeModel3D(e,s; strengths=(d1,fill(1.0,dims)), relaxation_times=(fill(0.10e-9,dims),fill(0.44e-9,dims)))
    points = [a,b,c]
    outputs = [forward3d(valid,model,source,points,pulse) for source in points]
    for i in 1:3, j in i+1:3
        @test norm(outputs[i][:,j]) > 1e-7*norm(outputs[i][:,i])
        @test outputs[i][:,j] ≈ outputs[j][:,i] rtol=2e-11
    end
end

@testset "Vector cavity resonance and physical dielectric decay" begin
    # In a homogeneous Ohmic dielectric the complex temporal root solves
    # s² + σ/(ε₀εr) s + |k|²/(μ₀ε₀εr) = 0.
    k, ei, sigma = [4.,7.,9.], 2.8, 0.003
    alpha = sigma/(2eps0*ei)
    omega = sqrt(dot(k,k)/(mu0*eps0*ei)-alpha^2)
    @test continuum_cavity_root(k,ei,sigma,(),()) ≈ -alpha+im*omega rtol=2e-14
    for material in cavity_materials()
        coarse, fine = (cavity_measurement(material...,r) for r in (1,2))
        @test fine.vector_shape_error < 1e-11
        @test fine.fit_relative_residual < 1e-11
        @test log2(coarse.phase_rel_error/fine.phase_rel_error) > 1.8
        if material[1] == :lossless
            @test fine.omega_rad_s ≈ fine.lossless_yee_omega_rad_s rtol=1e-12
            @test abs(fine.decay_per_s)/fine.omega_rad_s < 1e-12
        else
            @test fine.decay_per_s > 0
            @test log2(coarse.decay_rel_error/fine.decay_rel_error) > 1.65
        end
    end
end

@testset "Normal CPML return from all six faces" begin
    # κ=1 removes metric stretching. A PEC with zero convolution memory
    # returns the entire pulse in this window.
    for a in 1:3, s in (-1,1), e in (mod1(a+1,3),mod1(a+2,3)), result in cpml_measurements(a,s,e)
        @test result.reference_planar_rel_error < 4e-13
        @test result.pec_reflected_l2_over_incident > 0.8
        @test result.cpml_over_pec < (result.kappa_max == 1 ? 0.005 : 0.01)
    end
end

@testset "Compact three-dimensional CPML and per-pole state payloads" begin
    dims = (11,9,7)
    for p in ((2,1,3), (0,1,0), (0,0,0)), T in (Float32,Float64)
        state = GPRADFWI._yee3_state(KA.CPU(),(;n=dims,p),2,T)
        nx,ny,nz = dims
        # Four tangential derivatives on each of the two faces for every axis.
        face_words = 8 * (p[1]*ny*nz + p[2]*nx*nz + p[3]*nx*ny)
        @test sum(sizeof,(state.psiE...,state.psiH...)) == sizeof(T)*face_words
        @test sum(sizeof,(state.E...,state.H...)) == sizeof(T)*6nx*ny*nz
        @test sum(sizeof,state.Q) == sizeof(T)*2*3nx*ny*nz
    end
end

@testset "Signed Fresnel reflection from dielectric half-spaces" begin
    for target in (2.0,4.0,9.0)
        row = interface_measurement(target)
        impedance_ratio = sqrt(4/target)
        exact = (impedance_ratio-1)/(impedance_ratio+1)
        @test row.signed_reflection ≈ exact atol=5e-6
        # The ratio at 500 MHz carries the second-order dispersion error of the grid:
        # 0.8 % for permittivity 2 and 1.7 % for 9 on this grid, four times smaller
        # on cells of half the size (2026-12-08); the time integral above agrees to 1e-6.
        @test row.spectral_magnitude ≈ abs(exact) rtol=0.02
        @test sign(row.reflected_integral_V_s_m) == sign(exact)
    end
end
end
