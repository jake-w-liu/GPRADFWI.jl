using GPRADFWI, LinearAlgebra, Test

function test_yee3d_similarities(backend; precisions=(Float32,Float64))
    @testset "Rotations and changes of spatial and temporal scale in a 3D Debye medium" begin
        dims = (12,10,9)
        spacing = (.013,.009,.016)
        pml = (2,0,3)
        alpha = .018
        grid = YeeGrid3D(dims...;spacing,npml=pml,alpha_max=alpha)
        sites = CartesianIndices(dims)
        einf = [2.1 + 50sin(.37i+.39j-.23k)^2 for (i,j,k) in Tuple.(sites)]
        sigma = [.002 + .6cos(.13i-.27j+.17k)^2 for (i,j,k) in Tuple.(sites)]
        strength = (1.1, [1.9+sin(.4i+.2j+.1k) for (i,j,k) in Tuple.(sites)], .8)
        tau = (0., grid.dt .* (2.5 .+ einf ./ 40), grid.dt/900)
        model = DebyeModel3D(einf,sigma;strengths=strength,relaxation_times=tau)
        initial = (E=ntuple(c -> [.13sin(.45i-.67j+.31k+c) for (i,j,k) in Tuple.(sites)],3),
                   H=ntuple(c -> [.0003cos(.11i+.62j-.37k+c) for (i,j,k) in Tuple.(sites)],3))
        groups = ((:Ex,:Ey,:Ez),(:Hx,:Hy,:Hz))
        src = YeePoint3D(5,6,4,:Ey)
        rx = [YeePoint3D(loc...,c) for loc in ((2,3,2),(5,6,4),(10,8,7)) for group in groups for c in group]
        append!(rx,(src,src,YeePoint3D(1,4,4,:Ey)))
        wave = [1e-7sin(.4n)*exp(-((n-12)/8)^2) for n in 1:41]

        # Proper cyclic rotation preserves both the polar and axial vector signs.
        axes = (2,3,1)
        rotate(x) = ntuple(a -> x[axes[a]],3)
        rotate_map(x) = x isa Real ? x : permutedims(x,axes)
        function rotate_point(p)
            group = only(filter(g -> p.component in g,groups))
            component = group[findfirst(==(p.component),rotate(group))]
            return YeePoint3D(rotate((p.ix,p.iy,p.iz))...,component)
        end
        rotated_grid = YeeGrid3D(rotate(dims)...;spacing=rotate(spacing),npml=rotate(pml),
                                 dt=grid.dt,alpha_max=alpha)
        rotated_model = DebyeModel3D(rotate_map(einf),rotate_map(sigma);
                    strengths=map(rotate_map,strength),relaxation_times=map(rotate_map,tau))
        rotate_fields(f) = map(rotate_map,rotate(f))
        rotated_initial = (E=rotate_fields(initial.E),H=rotate_fields(initial.H))

        # For x' = Lx and t' = Lt, sigma and CPML alpha scale as 1/L,
        # relaxation times as L and the impressed point current moment as L^2.
        scale = 3.7
        scaled_grid = YeeGrid3D(dims...;spacing=scale.*spacing,dt=scale*grid.dt,
                                npml=pml,alpha_max=alpha/scale)
        scaled_model = DebyeModel3D(einf,sigma./scale;strengths=strength,
                                    relaxation_times=map(t -> scale .* t,tau))
        for precision in precisions
            run(g,m,s,r,w,f) = forward3d(g,m,s,r,w;backend,precision,initial_fields=f)
            field = run(grid,model,src,rx,wave,initial)
            rotfield = run(rotated_grid,rotated_model,rotate_point(src),rotate_point.(rx),wave,rotated_initial)
            simfield = run(scaled_grid,scaled_model,src,rx,scale^2 .* wave,initial)
            @test field[:,end-2] == field[:,end-1]
            @test iszero(field[:,end]) && iszero(rotfield[:,end]) && iszero(simfield[:,end])
            for r in 1:length(rx)-1
                trace = view(field,:,r)
                @test norm(trace) > 0
                @test norm(view(rotfield,:,r)-trace) <= 50eps(precision)*norm(trace)
                @test norm(view(simfield,:,r)-trace) <= 50eps(precision)*norm(trace)
            end
        end
    end
end

function test_yee3d_energy_balance(backend; precisions=(Float32,Float64))
    @testset "Joule dissipation in the staggered field energy of a closed 3D cavity" begin
        dims = (7,8,6)
        grid = YeeGrid3D(dims...;spacing=(.01,.008,.014))
        sites = CartesianIndices(dims)
        einf = [1.9+2.3sin(.31i+.23j-.5k)^2 for (i,j,k) in Tuple.(sites)]
        sigma = [.04+1.2cos(.52i-.11j+.17k)^2 for (i,j,k) in Tuple.(sites)]
        model = DebyeModel3D(einf,sigma)
        initial = (E=ntuple(c->[.17sin(.67i-.23j+.47k+c) for (i,j,k) in Tuple.(sites)],3),
                   H=ntuple(c->[.0004cos(.51i+.47j-.61k+c) for (i,j,k) in Tuple.(sites)],3))
        electric,magnetic = YeePoint3D[],YeePoint3D[]
        weights,conductivity = Float64[],Float64[]
        for I in sites,c in 1:3
            if I[c]<dims[c]
                push!(electric,YeePoint3D(Tuple(I)...,(:Ex,:Ey,:Ez)[c]))
                push!(weights,eps0*einf[I]); push!(conductivity,sigma[I])
            end
            if all(a -> a==c || I[a]<dims[a],1:3)
                push!(magnetic,YeePoint3D(Tuple(I)...,(:Hx,:Hy,:Hz)[c]))
            end
        end
        rx = vcat(electric,magnetic)
        src = YeePoint3D(3,4,3,:Ex)
        for precision in precisions
            f = Float64.(forward3d(grid,model,src,rx,zeros(28);backend,precision,initial_fields=initial))
            e,h = @view(f[:,1:length(electric)]),@view(f[:,length(electric)+1:end])
            # E is at integer times. H on the two adjacent half steps gives
            # the exact magnetic term for leapfrog with a closed PEC boundary.
            energy = [(dot(weights,e[t,:].^2)+mu0*dot(h[t,:],h[t+1,:]))/2 for t in 1:size(f,1)-1]
            joule = [grid.dt*dot(conductivity,((e[t,:]+e[t+1,:])/2).^2) for t in 1:length(energy)-1]
            @test all(>(0),energy) && all(>(0),joule)
            @test energy[end] < .65energy[1]
            @test maximum(abs,diff(energy)+joule) <= 15eps(precision)*energy[1]
        end
    end
end

function test_yee3d_shot_isolation(backend; precision=Float32)
    @testset "Concurrent shots share immutable inputs and own their field states" begin
        grid = YeeGrid3D(13,10,9;spacing=(.012,.013,.009),npml=(2,1,0))
        eps_input = fill(3.2,size(grid))
        eps_input[5:end,:,:] .= 7.8
        poles_input = fill(.6,size(grid)...,2)
        model = DebyeModel3D(eps_input,.003;strengths=poles_input,relaxation_times=(grid.dt,0.))
        eps_input .= -1.
        poles_input .= NaN
        initial = (E=ntuple(c->fill(.03c,size(grid)),3),H=ntuple(c->fill(.00017/c,size(grid)),3))
        before = deepcopy(initial)
        a,b = YeePoint3D(5,3,4,:Ex),YeePoint3D(4,6,5,:Ez)
        ra = [a,b,YeePoint3D(3,4,4,:Hy),a]
        rb = [b,YeePoint3D(4,6,4,:Hx)]
        wave = [4e-8sin(.51n) for n in 1:29]
        shots = (a,b,a)
        receivers = (ra,rb,ra)
        waves = (wave,view(wave,2:14),wave)
        original_wave = copy(wave)
        survey = forward3d_survey(grid,model,shots,receivers,waves;backend,precision,initial_fields=initial)
        independent = map(1:3) do shot
            Threads.@spawn forward3d(grid,model,shots[shot],receivers[shot],waves[shot];
                                     backend,precision,initial_fields=initial)
        end
        @test fetch.(independent) == survey
        @test survey[1] == survey[3]
        survey[1][1,1] = NaN
        @test all(isfinite,survey[3])
        @test initial == before && wave == original_wave
        @test all(>(0),model.eps_inf) && all(v -> all(==(.6),v),model.strengths)
    end
end
