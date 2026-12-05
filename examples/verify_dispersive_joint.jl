# julia --project=. examples/verify_dispersive_joint.jl OUTPUT [primary|primary_aperture|asymmetric]
module DispersiveJointVerification

using GPRADFWI, LinearAlgebra, Random, Statistics
include("run_dispersive_joint.jl")
const Survey=DispersiveJointExample
const SCENES=("primary","primary_aperture","asymmetric")

function tablerows(path)
    lines=readlines(path)
    fields=Symbol.(split(first(lines),','))
    return [NamedTuple{Tuple(fields)}(Tuple(split(s,','))) for s in lines[2:end]]
end

function is_result(dir,f)
    endswith(f,"_metrics.csv") || return false
    isfile(joinpath(dir,replace(f,"_metrics.csv"=>"_model.csv"))) || return false
    cols=split(open(readline,joinpath(dir,f)),',')
    return all(k->k in cols,("scene","case","train_snr_db","heldout_clean_relative"))
end

function band_errors(model,data,background,bands)
    return map(bands) do ids
        energy = 0.0
        residual = 0.0
        for i in ids
            for j in eachindex(data[i])
                energy += abs2(data[i][j]-background[i][j])
                residual += abs2(model[i][j]-data[i][j])
            end
        end
        sqrt(residual/energy)
    end
end

function check_profiles(path, row, maps, support, train, observed, host, fitted, errors)
    isfile(path) || return
    any(support) || error("conductivity profile has no saved inclusion support")
    bands = train.bands[fitted]
    free_norm = norm(errors[fitted])
    # The propagated complete field can be much larger than the scattered
    # signal used for normalization. Allow one Float64 roundoff per time step
    # on that field, capped by the waveform replay tolerance used below.
    rounded = map(bands) do ids
        total = sum(i -> sum(abs2,observed[i]),ids)
        scattered = sum(i -> sum(abs2,observed[i] - host[i]),ids)
        maximum(train.configs[i].nt for i in ids) * eps(Float64) * sqrt(total/scattered)
    end
    absolute_error = min(1e-8, norm(rounded))
    for profile in tablerows(path)
        conditional = map(copy, maps)
        props = (profile.eps, profile.deps, profile.tau_s, profile.fixed_sigma_Spm)
        # The fixed-pole control retains the spatial background pole maps.
        active = row.case == "common_support_fixed_poles" ? (1,4) : (1,2,3,4)
        for k in active
            conditional[k][support] .= parse(Float64,props[k])
        end
        pred = run_forward_survey(train.configs,train.waves,conditional...)
        conditional_norm = norm(band_errors(pred,observed,host,bands))
        for (label, key, native_norm) in (("free", :free_loss, free_norm),
                                          ("profile", :profile_loss, conditional_norm))
            reported = parse(Float64,getproperty(profile,key))
            isfinite(reported) && reported >= 0 || error("invalid $label loss in $path")
            # Historical fits used Float64. Float32 generation writes the
            # independently scored native losses alongside its optimizer losses.
            native_key = Symbol(key, "_native")
            reference = if hasproperty(profile,native_key)
                parse(Float64,getproperty(profile,native_key))
            elseif get(row,:fitting_precision,"Float64") == "Float64"
                reported
            else
                error("missing Float64 $label score for the Float32 fit in $path")
            end
            isapprox(sqrt(2reference),native_norm;rtol=2e-8,atol=absolute_error) ||
                error("$label residual norm in $path: recorded $(sqrt(2reference)), replayed $native_norm")
        end
    end
end

function verify(dir,name)
    ctx,bg,truth=Survey.scene(name)
    r=first(ctx.configs)
    xs=[c.source.ix for c in ctx.configs]
    test_x=fld.((xs[1:end-1]+xs[2:end]),2)
    isempty(intersect(test_x,xs)) || error("overlap in training and test sources")
    mask=name=="primary_aperture" ? Survey.aperture_mask(r,xs,bg) : ctx.param_mask
    target=truth[1] .!= bg[1]
    frequencies=r.source.fc.*[.2,1.,1.8]
    train,test=Survey.acquisition(r,xs,frequencies),Survey.acquisition(r,test_x,frequencies)
    gathers(a,m)=run_forward_survey(a.configs,a.waves,m...)
    td,tb,vd,vb=gathers(train,truth),gathers(train,bg),gathers(test,truth),gathers(test,bg)
    output=NamedTuple[]
    for file in sort(readdir(dir))
        is_result(dir,file) || continue
        row=only(tablerows(joinpath(dir,file)))
        row.scene==name || continue
        case=String(row.case)
        modelrows=tablerows(joinpath(dir,replace(file,"_metrics.csv"=>"_model.csv")))
        m=map(copy,bg)
        seen=falses(size(mask))
        support=falses(size(mask))
        for v in modelrows
            I=CartesianIndex(parse(Int,v.x),parse(Int,v.y))
            mask[I] && !seen[I] || error("invalid or duplicate model entry at $I")
            seen[I]=true
            for (a,value) in zip(m,(v.eps,v.deps,v.tau_s,v.sigma_Spm))
                a[I]=parse(Float64,value)
            end
            target[I]==parse(Bool,v.true_support) || error("target mismatch at $I")
            v.estimated_support=="missing" || (support[I]=parse(Bool,v.estimated_support))
        end
        seen==mask || error("incomplete model grid")
        sub=mask .& .!target
        contrast(f)=mean((m[f]-bg[f])[target])-mean((m[f]-bg[f])[sub])
        check(key,val;atol)=isapprox(parse(Float64,getproperty(row,key)),val;rtol=2e-8,atol) ||
                           error("$name $case $key disagrees with the independent replay: $val")
        check(:est_sigma_contrast_Spm,contrast(4);atol=2e-13)
        check(:est_eps_contrast,contrast(1);atol=2e-12)
        if row.support_iou!="missing"
            check(:support_iou,count(support .& target)/count(support .| target);atol=1e-12)
        end
        snr=parse(Float64,row.train_snr_db)
        observed=isfinite(snr) ? Survey.noise_data(td,tb,Xoshiro(240091),snr) : td
        train_pred,test_pred=gathers(train,m),gathers(test,m)
        err=band_errors(train_pred,observed,tb,train.bands)
        clean=band_errors(train_pred,td,tb,train.bands)
        held=band_errors(test_pred,vd,vb,test.bands)
        fitted=(startswith(case,"cellwise_") || endswith(case,"_nominal")) ? (2:2) : (1:3)
        average(x)=sqrt(mean(abs2,x))
        check(:train_relative,average(err);atol=1e-8)
        check(:train_clean_relative,average(clean);atol=1e-8)
        check(:heldout_clean_relative,average(held);atol=1e-8)
        if hasproperty(row,:fitted_band_train_relative)
            check(:fitted_band_train_relative,average(err[fitted]);atol=1e-8)
        end
        for (key,v) in zip((:heldout_low_relative,:heldout_nominal_relative,:heldout_high_relative),held)
            check(key,v;atol=1e-8)
        end
        check_profiles(joinpath(dir,replace(file,"_metrics.csv"=>"_profile.csv")),row,m,support,
                       train,observed,tb,fitted,err)
        push!(output,(;scene=name,case,eligible_cells=count(mask),training_position_count=length(xs),
                      heldout_position_count=length(test_x),
                      fitted_frequencies_hz=join(round.(Int,frequencies[fitted]),'+'),
                      fitted_gathers=length(fitted)*length(xs),fitted_band_train_relative=average(err[fitted]),
                      all_band_train_position_relative=average(err),all_band_clean_heldout_relative=average(held),
                      eps_contrast=contrast(1),sigma_contrast_Spm=contrast(4),train_snr_db=snr))
        println("Verified $name $case with native Float64 time stepping")
        flush(stdout)
    end
    isempty(output) && error("no $name model/metric pairs found in $dir")
    Survey.csv(joinpath(dir,"$(name)_cpu_replay.csv"),output)
    return output
end

function aggregate(dir)
    verified=Dict{Tuple{String,String},NamedTuple}()
    for f in sort(readdir(dir))
        any(name->f=="$(name)_cpu_replay.csv",SCENES) || continue
        for row in tablerows(joinpath(dir,f))
            verified[(row.scene,row.case)]=row
        end
    end
    metrics=NamedTuple[]
    profiles=NamedTuple[]
    for f in sort(readdir(dir))
        is_result(dir,f) || continue
        r=only(tablerows(joinpath(dir,f)))
        check=get(verified,(r.scene,r.case),nothing)
        isnothing(check) && error("native CPU verification missing for $(r.scene) $(r.case)")
        push!(metrics,merge(r,(;check.fitted_frequencies_hz,check.fitted_gathers,
                          check.fitted_band_train_relative,check.all_band_train_position_relative,
                          check.all_band_clean_heldout_relative)))
        profile_path=joinpath(dir,replace(f,"_metrics.csv"=>"_profile.csv"))
        if isfile(profile_path)
            append!(profiles,[merge((;r.scene,r.case),p) for p in tablerows(profile_path)])
        end
    end
    isempty(metrics) && error("no fit results to aggregate")
    sort!(metrics;by=r->(r.scene,r.case))
    sort!(profiles;by=r->(r.scene,r.case,parse(Float64,r.fixed_sigma_Spm)))
    # Releases produced before/after additional source metadata can have
    # differently ordered CSV columns. Align by name before writing every row.
    for (filename, rows) in (("dispersive_joint_results.csv",metrics),
                             ("dispersive_joint_profiles.csv",profiles))
        isempty(rows) && continue
        fields=Tuple(union([collect(keys(r)) for r in rows]...))
        aligned=[NamedTuple{fields}(Tuple(get(r,k,missing) for k in fields)) for r in rows]
        Survey.csv(joinpath(dir,filename),aligned)
    end
    geometries=NamedTuple[]
    for f in sort(readdir(dir))
        endswith(f,"_acquisition.csv") || continue
        f=="dispersive_joint_acquisition.csv" && continue
        scene=replace(f,r"_(?:(?:all|clean|noise|controls|support)_)?acquisition\.csv$"=>"")
        scene in SCENES || continue
        for r in tablerows(joinpath(dir,f))
            push!(geometries,(;scene,r.set,r.shot,r.x,r.y,r.frequency_hz,r.nt,r.dt_s,
                              r.receiver_count,r.nx,r.ny,r.eligible_cells))
        end
    end
    unique!(geometries)
    sort!(geometries;by=r->(r.scene,r.set,parse(Float64,r.frequency_hz),parse(Int,r.x)))
    Survey.csv(joinpath(dir,"dispersive_joint_acquisition.csv"),geometries)
    return (;nmodels=length(metrics),nprofiles=length(profiles),ngathers=length(geometries))
end

end

if abspath(PROGRAM_FILE)==@__FILE__
    length(ARGS) in (1,2) || error("supply an output directory and an optional scene")
    if length(ARGS)==2 && ARGS[2]=="aggregate"
        println(DispersiveJointVerification.aggregate(ARGS[1]))
    else
        for name in (length(ARGS)==1 ? ("primary","asymmetric","primary_aperture") : (ARGS[2],))
            DispersiveJointVerification.verify(ARGS[1],name)
        end
        length(ARGS)==1 && println(DispersiveJointVerification.aggregate(ARGS[1]))
    end
end
