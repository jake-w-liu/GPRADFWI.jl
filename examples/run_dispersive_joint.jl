# julia +1.13.5 --threads=1,4 --project=. examples/run_dispersive_joint.jl OUTPUT [cpu|cuda|metal] [primary|primary_aperture|asymmetric] [all|clean|noise|controls|support] [batch_size]
# Single-band controls use one transmission per source position. The broadband
# fits use three independent transmissions per position, with equal band weight
# after normalization by the measured scattered energy. The 30 dB experiment
# sets the white-noise norm separately for each training gather relative to
# that gather's scattered field. Validation transmitters are interleaved.
module DispersiveJointExample

using GPRADFWI, LinearAlgebra, Printf, Random, Statistics
include(joinpath(@__DIR__, "provenance.jl"))
module Primary
include("full_domain_problem.jl")
end
module Reduced
include("revision_reduced_common.jl")
end

function scene(name)
    if name in ("primary","primary_aperture")
        ctx = Primary.build_full_domain_context()
        host = Primary.build_initial_model(ctx)
        truth = (ctx.eps_inf_true,ctx.deps_true,ctx.tau_true,ctx.sigma_true)
    elseif name == "asymmetric"
        ctx = Reduced.build_reduced_multisource_context()
        host = Reduced.build_initial_model(ctx)
        truth = map(copy,host)
        # A second target with opposite conductivity sign, displaced center
        # and asymmetric outline. Its definition is used only to generate and score data.
        for I in findall(ctx.param_mask)
            dx,dy = I[1]-(ctx.pipe_cx-2.7), I[2]-(ctx.pipe_cy+.9)
            th = atan(dy,dx)
            if hypot(dx,dy) <= 3.8*(1+.21*cos(2th)+.12*sin(3th))
                for (m,p) in zip(truth,(9.5,6.8,.68e-9,.012))
                    m[I] = p
                end
            end
        end
    else
        throw(ArgumentError("scene must be primary, primary_aperture or asymmetric"))
    end
    return ctx,host,truth
end

# This search region uses only the source aperture, the absorbing-layer bounds
# and the initial host. It does not require an expected target center or depth.
function aperture_mask(ref,xpos,bg)
    lo,hi=extrema(xpos)
    npml=ref.cpml.npml
    mask=falses(ref.nx,ref.ny)
    for j in max(ref.source.iy+1,npml+1):ref.ny-npml, i in max(lo,npml+1):min(hi,ref.nx-npml)
        mask[i,j]=bg[2][i,j]>0 && bg[3][i,j]>0
    end
    return mask
end

function acquisition(ref, xpos, frequencies)
    configs=FDTDConfig[]
    bands=UnitRange{Int}[]
    for f in frequencies
        # Capture the delayed low-frequency wavelet and its return.
        nt=max(ref.nt,ceil(Int,(1.5/f + max(8.5e-9,1.5/f))/ref.dt))
        start=length(configs)+1
        for x in xpos
            src=SourceConfig(f,x,ref.source.iy,1.5/f)
            c=FDTDConfig(ref.nx,ref.ny,ref.dx,ref.dy,ref.dt,nt,ref.cpml,src,ref.rx_ix,ref.rx_iy)
            push!(configs,c)
        end
        push!(bands,start:length(configs))
    end
    return (;configs,bands,waves=create_source.(configs))
end

function noise_data(clean, bg, rng, snr)
    return map(clean,bg) do d,d_bg
        z=randn(rng,size(d))
        d .+ z.*(norm(d-d_bg)/(norm(z)*10.0^(snr/20)))
    end
end

# Keep the dense reduction order of sum(abs2, a-b) and reuse the
# difference buffer across shots and across bands of different lengths.
function difference_energy!(work,a,b)
    axes(a)==axes(b) || throw(DimensionMismatch("the two gathers have different dimensions"))
    resize!(work,length(a))
    # Indexed views can use Cartesian indices even when work is a vector.
    for (j,i) in enumerate(eachindex(a,b))
        work[j]=a[i]-b[i]
    end
    return sum(abs2,work)
end

function weights(obs,bg,bands)
    w=ones(length(obs))
    work=Vector{promote_type(eltype(first(obs)),eltype(first(bg)))}(undef,0)
    for b in bands
        w[b] .= inv(sqrt(sum(i->difference_energy!(work,obs[i],bg[i]),b)))
    end
    return w
end

function relative_scatter(pred, reference, host, bands)
    T=promote_type(eltype(first(pred)),eltype(first(reference)),eltype(first(host)))
    work=Vector{T}(undef,0)
    return sqrt(mean(b -> sum(i->difference_energy!(work,pred[i],reference[i]),b) /
                           sum(i->difference_energy!(work,reference[i],host[i]),b),bands))
end

function csv(file,rows)
    isempty(rows) && return
    open(file,"w") do io
        println(io,join(keys(first(rows)),','))
        foreach(r->println(io,join(values(r),',')),rows)
    end
end

function experiment(out;name="primary",selection="all",backend=nothing,batch_size=isnothing(backend) ? 1 : 5)
    selection in ("all","clean","noise","controls","support") || throw(ArgumentError("unknown case group $selection"))
    mkpath(out)
    # The code of the run in a table of its own, so that the other tables keep the
    # form that verify_dispersive_joint.jl reads.
    open(joinpath(out,"$(name)_$(selection)_provenance.csv"),"w") do io
        println(io,"# ",provenance())
        println(io,"scene,selection")
        println(io,name,",",selection)
    end
    ctx,bg,truth=scene(name)
    ref=first(ctx.configs)
    xs=[c.source.ix for c in ctx.configs]
    # The historical primary rectangle incorporates prior knowledge of the
    # target neighborhood. The aperture case uses the same data and broader support.
    mask=name=="primary_aperture" ? aperture_mask(ref,xs,bg) : ctx.param_mask
    tmask=truth[1] .!= bg[1]
    held=[(a+b)÷2 for (a,b) in zip(xs[1:end-1],xs[2:end])]
    isempty(intersect(xs,held)) || error("test shots must be disjoint from training shots")
    freq=ref.source.fc .* [0.2,1.0,1.8]
    train,validation=acquisition(ref,xs,freq),acquisition(ref,held,freq)
    # Synthesize independent train/test gathers on the native Float64 forward solver.
    clean=run_forward_survey(train.configs,train.waves,truth...)
    train_host=run_forward_survey(train.configs,train.waves,bg...)
    validation_clean=run_forward_survey(validation.configs,validation.waves,truth...)
    validation_host=run_forward_survey(validation.configs,validation.waves,bg...)
    # Compare every final material map in the same native Float64 wave solver.
    # The optimizer's actual precision-dependent losses remain in its history.
    forward(survey,m)=run_forward_survey(survey.configs,survey.waves,m...)
    nominal=train.bands[2]
    csv(joinpath(out,"$(name)_$(selection)_acquisition.csv"),
        [(;set=d,shot=k,x=c.source.ix,y=c.source.iy,frequency_hz=c.source.fc,nt=c.nt,
           dt_s=c.dt,receiver_count=length(c.rx_ix),nx=c.nx,ny=c.ny,
           eligible_cells=count(mask),backend=isnothing(backend) ? "native" : string(nameof(typeof(backend))),
           batch_size,julia=string(VERSION)) for (d,survey) in (("train",train),("heldout",validation))
                                                    for (k,c) in enumerate(survey.configs)])
    function score(case,m,obs,snr,result,time,fitted_bands)
        pred=forward(train,m)
        heldout=forward(validation,m)
        smooth=!isnothing(result)
        function targetcontrast(x,f)
            anomaly=x-bg[f]
            mean(anomaly[tmask])-mean(anomaly[mask .& .!tmask])
        end
        iou=smooth ? count(result.support .& tmask)/count(result.support .| tmask) : missing
        row=(;scene=name,case,train_snr_db=snr,train_sources=length(xs),heldout_sources=length(held),
             eligible_cells=count(mask),true_target_cells=count(tmask),fit_seconds=time,
             fitting_backend=isnothing(backend) ? "native" : string(nameof(typeof(backend))),
             fitting_precision=string(GPRADFWI._field_precision(backend)),scoring_precision="Float64",
             fitted_frequencies_hz=join(round.(Int,freq[fitted_bands]),'+'),
             fitted_gathers=sum(length,train.bands[fitted_bands]),
             fitted_band_train_relative=relative_scatter(pred,obs,train_host,train.bands[fitted_bands]),
             train_relative=relative_scatter(pred,obs,train_host,train.bands),
             train_clean_relative=relative_scatter(pred,clean,train_host,train.bands),
             heldout_clean_relative=relative_scatter(heldout,validation_clean,validation_host,validation.bands),
             heldout_low_relative=relative_scatter(heldout,validation_clean,validation_host,validation.bands[1:1]),
             heldout_nominal_relative=relative_scatter(heldout,validation_clean,validation_host,validation.bands[2:2]),
             heldout_high_relative=relative_scatter(heldout,validation_clean,validation_host,validation.bands[3:3]),
             true_sigma_contrast_Spm=targetcontrast(truth[4],4),est_sigma_contrast_Spm=targetcontrast(m[4],4),
             true_eps_contrast=targetcontrast(truth[1],1),est_eps_contrast=targetcontrast(m[1],1),
             true_target_eps=mean(truth[1][tmask]),est_target_eps=mean(m[1][tmask]),
             true_target_deps=mean(truth[2][tmask]),est_target_deps=mean(m[2][tmask]),
             true_target_tau_ns=mean(truth[3][tmask])*1e9,est_target_tau_ns=mean(m[3][tmask])*1e9,
             true_target_sigma_Spm=mean(truth[4][tmask]),est_target_sigma_Spm=mean(m[4][tmask]),
             eps_rmse=sqrt(mean(abs2,m[1][mask]-truth[1][mask])),
             sigma_rmse_Spm=sqrt(mean(abs2,m[4][mask]-truth[4][mask])),
             support_iou=iou,material_rank=smooth ? result.material_rank : missing,
             scaled_material_condition=smooth ? result.condition : missing,
             sigma_independent_fraction=smooth ? result.sigma_independent_fraction : missing)
        prefix=joinpath(out,"$(name)_$case")
        csv(prefix*"_metrics.csv",[row])
        csv(prefix*"_model.csv",[(;x=I[1],y=I[2],eps=m[1][I],deps=m[2][I],
                                  tau_s=m[3][I],sigma_Spm=m[4][I],true_support=tmask[I],
                                  estimated_support=smooth ? result.support[I] : missing)
                                 for I in findall(mask)])
        if smooth
            csv(prefix*"_history.csv",result.history)
            if !isempty(result.initial_geometry)
                labels=("center_x","center_y","radius_x_cells","cos_2","sin_2","cos_3","sin_3","cos_4","sin_4")
                csv(prefix*"_geometry.csv",[(;parameter=labels[i],initial=result.initial_geometry[i],
                                             estimate=result.geometry[i]) for i in eachindex(labels)])
            end
            csv(prefix*"_jacobian.csv",[(;index=i,singular_value=s) for (i,s) in pairs(result.singular_values)])
            bands = train.bands[fitted_bands]
            native_loss(gathers) = 0.5 * length(bands) * relative_scatter(gathers,obs,train_host,bands)^2
            free_loss_native = native_loss(pred)
            profiles = map(result.profile) do p
                conditional = map(copy,m)
                for k in (case == "common_support_fixed_poles" ? (1,4) : (1,2,3,4))
                    conditional[k][result.support] .= p.material[k]
                end
                (;fixed_sigma_Spm=p.sigma,eps=p.material[1],deps=p.material[2],tau_s=p.material[3],
                  profile_loss=p.loss,free_loss=last(result.history).loss,free_loss_native,
                  profile_loss_native=native_loss(forward(train,conditional)))
            end
            csv(prefix*"_profile.csv",profiles)
        end
        println(row)
        flush(stdout)
    end
    function cellwise(obs,param_type,poles,sigma_scale)
        return run_fwi_multisource(train.configs[nominal],obs[nominal],train.waves[nominal],
                   bg[1],poles...,bg[4],mask;max_iter=50,param_type,gradient_backend=:adjoint,
                   lambda=1.,lambda_sigma=1e4,eps_scale=1.,sigma_scale,batch_size,backend,verbose=false)
    end
    function cell_history(case,r)
        csv(joinpath(out,"$(name)_$(case)_history.csv"),
            [(;iteration=k-1,total=r.loss_history[k],data=r.loss_data_history[k],
               reg_eps=r.loss_reg_eps_history[k],reg_sigma=r.loss_reg_sigma_history[k])
             for k in eachindex(r.loss_history)])
    end
    host_poles=(bg[2],bg[3])
    physical_scale=median(bg[4][mask])/median(bg[1][mask])
    if selection in ("controls","all")
        for (case,poles,scale) in (("cellwise_unscaled",host_poles,1.),
                                    ("cellwise_scaled",host_poles,physical_scale),
                                    ("cellwise_oracle_poles",(truth[2],truth[3]),physical_scale))
            time=@elapsed r=cellwise(clean,:both,poles,scale)
            cell_history(case,r)
            score(case,(r.eps_inf_est,poles...,r.sigma_est),clean,Inf,nothing,time,2:2)
        end
    end
    choices = selection == "all" ? ("support","clean","noise") : (selection,)
    for choice in choices
        choice == "controls" && continue
        snr = choice=="noise" ? 30. : Inf
        obs = isinf(snr) ? clean : noise_data(clean,train_host,Xoshiro(240091),snr)
        w=weights(obs,train_host,train.bands)
        # Seed only from nominal-band shot data of the case being fitted.
        seedtime=@elapsed image=cellwise(obs,:eps_inf,host_poles,physical_scale).eps_inf_est
        csv(joinpath(out,"$(name)_$(choice)_initial_image.csv"),
            [(;x=I[1],y=I[2],eps_initial=image[I],eps_host=bg[1][I]) for I in findall(mask)])
        allshot=eachindex(obs)
        cases=choice=="support" ? (("common_support_fixed_poles",false,nothing,allshot),
                                    ("oracle_geometry",true,tmask,allshot),
                                    ("oracle_geometry_nominal",true,tmask,nominal)) :
                                  ((choice=="clean" ? "four_material" : "four_material_noise",true,nothing,allshot),)
        for (case,fit_poles,fixed_support,fitted) in cases
            println("Fitting $name $case from a $seedtime s cellwise image")
            flush(stdout)
            time=@elapsed result=GPRADFWI.fit_dispersive_inclusion(train.configs[fitted],obs[fitted],train.waves[fitted],bg...,mask,image;
                                              shot_weights=w[fitted],fit_poles,fixed_support,backend,batch_size,
                                              sigma_profile=(median(bg[4][mask]),))
            m=(result.eps_inf_est,result.deps_est,result.tau_est,result.sigma_est)
            score(case,m,obs,snr,result,time+seedtime,fitted==nominal ? (2:2) : eachindex(freq))
        end
    end
end

function main(args=ARGS)
    length(args) in 1:5 || throw(ArgumentError("supply an output directory and optional backend, scene, case group and maximum shot batch size"))
    device=get(args,2,"cpu")
    backend = if device=="cuda"
        @eval begin
            using CUDA
            CUDA.CUDABackend()
        end
    elseif device=="metal"
        @eval begin
            using Metal
            Metal.MetalBackend()
        end
    elseif device=="cpu"
        nothing
    else
        throw(ArgumentError("choose cpu, cuda or metal"))
    end
    batch_size=length(args)==5 ? parse(Int,args[5]) : (isnothing(backend) ? 1 : 5)
    Base.invokelatest(experiment,first(args);name=get(args,3,"primary"),selection=get(args,4,"all"),backend,batch_size)
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    DispersiveJointExample.main()
end
