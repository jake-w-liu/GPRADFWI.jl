# julia --project=. examples/run_inversion3d.jl OUTPUT [cpu|cuda|metal] [all|field|material|support|geometry|assemble|replay]
# Noise-free, staggered 3D electric-dipole data for a bounded tilted inclusion
# in a known layered host. The vertical validation source orientation is absent
# from training. Geometry fits use a compact ellipsoid prior followed by free
# boundary-voxel updates. Reported material condition numbers hold the final
# support fixed. The replay mode recomputes survey scores from saved voxel maps.
module Inversion3DExample

using GPRADFWI, LinearAlgebra, Statistics
import GPRADFWI: TraceFit

function problem()
    grid=YeeGrid3D(32,26,23;spacing=(.010,.011,.010),npml=3)
    n=size(grid)
    e=ones(n); sig=zeros(n)
    de1=zeros(n); de2=zeros(n); tau1=fill(.26e-9,n); tau2=fill(.95e-9,n)
    for I in CartesianIndices(e)
        if I[3]>=6
            e[I],sig[I],de1[I],de2[I]=4.2,.006,2.8,.85
        end
        if I[3]>=18
            e[I],sig[I],de1[I],de2[I],tau1[I],tau2[I]=6.3,.012,3.5,1.7,.38e-9,1.3e-9
        end
    end
    host=DebyeModel3D(e,sig;strengths=(de1,de2),relaxation_times=(tau1,tau2))
    true_support=falses(n)
    for I in CartesianIndices(e)
        x,y,z=I[1]-16.3,I[2]-13.5,I[3]-12.4
        true_support[I]=((x+.28z)/3.5)^2+((y-.21x)/2.55)^2+(z/2.25)^2<=1
    end
    p=YeePoint3D
    train=[p(7,7,5,:Ex),p(26,7,5,:Ey),p(7,20,5,:Ey),p(26,20,5,:Ex),p(16,14,5,:Ey)]
    held=[p(16,8,5,:Ez),p(23,17,5,:Ex),p(11,15,5,:Ey)]
    # The voxel search spans the transmitter aperture and the known upper
    # soil layer. The ellipsoid supplies synthetic truth and a separate oracle.
    xs,ys=getproperty.(train,:ix),getproperty.(train,:iy)
    mask=falses(n)
    mask[minimum(xs):maximum(xs),minimum(ys):maximum(ys),6:17].=true
    receivers=[p(i,j,5,c) for i in 5:4:29 for j in 5:4:21 for c in (:Ex,:Ey,:Ez)]
    return (;grid,host,true_support,mask,train,held,receivers,
            foreground=(9.6,6.4,.54e-9,.002),frequencies=[220e6,650e6,1100e6])
end

function inclusion(ctx,x;fit_poles)
    host=ctx.host
    e,s=copy(host.eps_inf),copy(host.sigma)
    e[ctx.true_support].=x[1]
    s[ctx.true_support].=x[4]
    if fit_poles
        d,t=copy(host.strengths[1]),copy(host.relaxation_times[1])
        d[ctx.true_support].=x[2]
        t[ctx.true_support].=x[3]
    else
        d,t=host.strengths[1],host.relaxation_times[1]
    end
    return DebyeModel3D(e,s;strengths=(d,host.strengths[2]),relaxation_times=(t,host.relaxation_times[2]))
end

function acquisition(ctx,positions)
    sources=YeePoint3D[]
    waves=Vector{Float64}[]
    bands=UnitRange{Int}[]
    for f in ctx.frequencies
        nt=ceil(Int,(1.5/f+max(5e-9,1.5/f))/ctx.grid.dt)
        t=((1:nt).-0.5).*ctx.grid.dt
        a=(pi*f .* (t .-1.5/f)).^2
        w=1e-6 .* (1 .-2 .*a).*exp.(-a)
        start=length(sources)+1
        append!(sources,positions)
        append!(waves,fill(w,length(positions)))
        push!(bands,start:length(sources))
    end
    return (;sources,waves,receivers=fill(ctx.receivers,length(sources)),bands)
end

function apply(ctx,survey,m;backend=nothing)
    forward3d_survey(ctx.grid,m,survey.sources,survey.receivers,survey.waves;backend)
end

# The fit retains each prediction. Allocate its vector once and fill in
# shot order, with time varying fastest within each receiver.
function weighted_traces(records,baseline,weights)
    return weighted_traces!(Vector{Float64}(undef,sum(length,records)),records,baseline,weights)
end

function weighted_traces!(traces,records,baseline,weights)
    offset=0
    for k in eachindex(records,baseline,weights)
        shot,bg=records[k],baseline[k]
        axes(shot)==axes(bg) || throw(DimensionMismatch("gather and background differ for shot $k"))
        for i in eachindex(shot,bg)
            offset+=1
            traces[offset]=weights[k]*(shot[i]-bg[i])
        end
    end
    offset==length(traces) || throw(DimensionMismatch("incorrect trace buffer length"))
    return traces
end

# Contour trials consume only the scalar loss. The Jacobian still needs
# independent predictions from weighted_traces.
function trial_loss!(work,records,baseline,weights,data)
    weighted_traces!(work,records,baseline,weights)
    work .-= data
    return sum(abs2,work)/2
end

# Reuse one shot buffer while preserving the dense sum(abs2, x-y) order.
function band_energy!(work,x,y,band)
    return sum(band) do k
        a,b=x[k],y[k]
        axes(a)==axes(b) || throw(DimensionMismatch("different gather shapes for shot $k"))
        resize!(work,length(a))
        for (j,i) in enumerate(eachindex(a,b))
            work[j]=a[i]-b[i]
        end
        sum(abs2,work)
    end
end

function band_error_ratios(a,b,bg,bands)
    T=promote_type(eltype(first(a)),eltype(first(b)),eltype(first(bg)))
    work=Vector{T}(undef,0)
    return [band_energy!(work,a,b,band)/band_energy!(work,b,bg,band) for band in bands]
end

band_errors(a,b,bg,bands)=sqrt.(band_error_ratios(a,b,bg,bands))

function csv(path,rows)
    open(path,"w") do io
        println(io,join(keys(first(rows)),','))
        for r in rows
            println(io,join(values(r),','))
        end
    end
end

# Unit-sphere coordinates under a lower-triangular transform. Center and
# radii are expressed in x-grid spacings and the three shear terms are free.
function distances(points,p)
    return map(points) do I
        u=(I[1]-p[1])/p[4]
        v=(I[2]-p[2])/p[5]-p[7]*u
        w=(I[3]-p[3])/p[6]-p[8]*u-p[9]*v
        min(p[4],p[5],p[6])*(1-hypot(u,v,w))
    end
end

function image_seeds(grid,mask,image,host)
    cells=findall(mask)
    ratio=grid.spacing./grid.spacing[1]
    delta=image-host
    a=abs.(delta[cells])
    lo,hi=extrema(a)
    hi>lo || error("the cellwise image has no contrast")
    function between(t)
        f=a.>=t
        count(f)*count(.!f)*(mean(a[f])-mean(a[.!f]))^2
    end
    levels=range(lo,hi;length=64)[2:end-1]
    threshold=levels[argmax(between.(levels))]
    offsets=CartesianIndex.(((1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)))
    seeds=Vector{Float64}[]
    for sign in (1.,-1.)
        candidates=cells[sign.*delta[cells].>=threshold]
        unseen=Set(candidates); best=CartesianIndex{3}[]; max_energy=0.
        for start in candidates
            start in unseen || continue
            region=[start]; delete!(unseen,start); k=1
            while k<=length(region)
                for d in offsets
                    neighbor=region[k]+d
                    if neighbor in unseen
                        push!(region,neighbor); delete!(unseen,neighbor)
                    end
                end
                k+=1
            end
            energy=sum(I->abs2(delta[I]),region)
            if energy>max_energy
                best,max_energy=region,energy
            end
        end
        isempty(best) && continue
        locations=[I[j]*ratio[j] for I in best,j in 1:3]
        center=vec(mean(locations;dims=1))
        b=locations.-center'
        # Covariance of a uniform solid unit sphere is I/5. Half-cell
        # variance stabilizes seeds with one or two image samples in a direction.
        L=cholesky(Symmetric(5*(b'*b)/length(best)+.25I)).L
        push!(seeds,[center...,L[1,1],L[2,2],L[3,3],L[2,1]/L[2,2],
                     L[3,1]/L[3,3],L[3,2]/L[3,3],mean(image[best])])
    end
    return seeds
end

function voxel_mixture(host,cells,q,p)
    values=map((host.eps_inf,host.strengths[1],host.relaxation_times[1],host.sigma),p) do bg,v
        field=copy(bg)
        @inbounds for j in eachindex(cells)
            I=cells[j]
            field[I]+=q[j]*(v-bg[I])
        end
        field
    end
    return DebyeModel3D(values[1],values[4];strengths=(values[2],host.strengths[2]),
                       relaxation_times=(values[3],host.relaxation_times[2]))
end

function fit_geometry(grid,host,mask,image,tr,observed,baseline,weights;backend=nothing)
    cells=findall(mask); ratio=grid.spacing./grid.spacing[1]
    points=[ntuple(j->I[j]*ratio[j],3) for I in cells]
    waves(m)=forward3d_survey(grid,m,tr.sources,tr.receivers,tr.waves;backend)
    stack(records)=weighted_traces(records,baseline,weights)
    data=stack(observed)
    mix(q,p)=voxel_mixture(host,cells,q,p)
    predict(q,p)=stack(waves(mix(q,p)))
    lo=[1.,.05,.04e-9,0.]; hi=[25.,25.,2e-9,.08]; sc=[4.,3.,.3e-9,.006]
    hostvalues=[median(a[mask]) for a in (host.eps_inf,host.strengths[1],host.relaxation_times[1],host.sigma)]
    lower=[minimum(p->p[k],points) for k in 1:3]
    upper=[maximum(p->p[k],points) for k in 1:3]
    shape_lo=vcat(lower,fill(.65,3),fill(-1.,3))
    shape_hi=vcat(upper,(upper-lower)./2,ones(3))
    step=GPRADFWI._field_precision(backend)===Float32 ? cbrt(Float64(eps(Float32))) : 2e-4
    occupancy(p,width)=(1 .+tanh.(distances(points,p)./width))./2
    history=NamedTuple[]
    function record!(stage,hist)
        append!(history,[(;stage,iteration=k-1,loss=f) for (k,f) in pairs(hist)])
        println("3D inclusion $stage: ",last(hist)); flush(stdout)
    end
    # The training waveforms select between the leading positive and negative
    # connected image anomalies. Test shots and the synthetic truth are unavailable here.
    seeds=image_seeds(grid,mask,image,host.eps_inf)
    winner=Float64[]; best=Inf
    for (k,seed) in pairs(seeds)
        shape=clamp.(seed[1:9],shape_lo,shape_hi)
        q=occupancy(shape,1.2)
        init=clamp.(vcat(seed[10],hostvalues[2:4]),lo,hi)
        prop,hist=TraceFit.fit_traces(z->predict(q,z),data,init,sc,lo,hi;max_iter=4,ridge=1e-4,h=step)
        record!("seed_$k",hist)
        if last(hist)<best
            winner,best=vcat(shape,prop),last(hist)
        end
    end
    isempty(winner) && error("no waveform-supported image candidate")
    initial=copy(winner)
    scale=vcat(fill(3.,3),fill(2.,3),fill(.2,3),sc)
    for width in (1.2,.55,.22)
        f=p->predict(occupancy(p,width),Tuple(p[10:13]))
        winner,hist=TraceFit.fit_traces(f,data,winner,scale,vcat(shape_lo,lo),vcat(shape_hi,hi);
                                         max_iter=6,ridge=1e-4,h=step)
        record!("width_$width",hist)
    end
    distance=distances(points,winner)
    supports=filter(any,[distance.>=cut for cut in (-.35,-.15,0.,.15,.35)])
    isempty(supports) && error("the smooth contour misses every eligible voxel")
    prop=winner[10:13]
    work=similar(data)
    cost(q,p)=trial_loss!(work,waves(mix(q,p)),baseline,weights,data)
    support=argmin(q->cost(q,prop),supports)
    fit_material(q,p)=TraceFit.fit_traces(z->predict(q,z),data,p,sc,lo,hi;max_iter=15,ridge=1e-4,h=step)
    prop,hist=fit_material(support,prop); record!("binary",hist)
    offsets=CartesianIndex.(((1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)))
    for sweep in 1:3
        last(hist)<1e-20 && break
        bitmap=falses(size(mask)); bitmap[mask]=support
        edges=findall(I->any(d->checkbounds(Bool,mask,I+d) && mask[I+d] && bitmap[I]!=bitmap[I+d],offsets),cells)
        isempty(edges) && break
        edgemask=falses(size(mask)); edgecells=cells[edges]; edgemask[edgecells].=true
        state=mix(support,prop); g=zeros(length(edges))
        for k in eachindex(tr.sources)
            r=gradient3d(grid,state,tr.sources[k],tr.receivers[k],tr.waves[k],observed[k];
                         mask=edgemask,pole_gradients=true,backend)
            bars=(r.gradient.eps_inf,r.gradient.strengths[1],r.gradient.relaxation_times[1],r.gradient.sigma)
            for (b,v,bg) in zip(bars,prop,(host.eps_inf,host.strengths[1],host.relaxation_times[1],host.sigma))
                g .+= weights[k]^2 .* b.*(v .-bg[edgecells])
            end
        end
        gain=(2 .*support[edges].-1).*g
        order=sort(findall(>(0),gain);by=j->gain[j],rev=true)
        isempty(order) && break
        trials=[edges[order[1:k]] for k in unique(min.(length(order),(8,4,2,1)))]
        append!(trials,[[edges[j]] for j in order[2:min(end,8)]])
        accepted=false
        for choice in trials
            trial=copy(support); trial[choice].=.!trial[choice]
            if any(trial) && cost(trial,prop)<last(hist)
                support=trial; prop,hist=fit_material(support,prop)
                record!("boundary_$sweep",hist); accepted=true; break
            end
        end
        accepted || break
    end
    bitmap=falses(size(mask)); bitmap[mask]=support
    _,J=TraceFit.trace_jacobian(z->predict(support,z),prop,sc,lo,hi;h=step)
    s=svdvals(J); rank=count(>(maximum(size(J))*eps(Float64)*first(s)),s)
    return (;model=mix(support,prop),support=bitmap,initial,geometry=winner[1:9],history,rank,
            condition=rank==4 ? first(s)/last(s) : Inf)
end

function generate(dir;backend=nothing,selection="all")
    selection in ("field","material","support","geometry","all") ||
        throw(ArgumentError("choose all, field, material, geometry or support"))
    mkpath(dir)
    ctx=problem()
    host=ctx.host
    truth=inclusion(ctx,ctx.foreground;fit_poles=true)
    tr=acquisition(ctx,ctx.train)
    te=acquisition(ctx,ctx.held)
    train,baseline=apply(ctx,tr,truth),apply(ctx,tr,host)
    held,heldbase=apply(ctx,te,truth),apply(ctx,te,host)
    weights=ones(length(tr.sources))
    energy_work=Float64[]
    for band in tr.bands
        weights[band].=inv(sqrt(band_energy!(energy_work,train,baseline,band)))
    end
    rows=NamedTuple[]
    function score(name,m,fitbands,known_support,rank,condition,estimated_support=nothing)
        fields=(m.eps_inf,m.sigma,m.strengths...,m.relaxation_times...)
        background=(host.eps_inf,host.sigma,host.strengths...,host.relaxation_times...)
        all(a[.!ctx.mask]==b[.!ctx.mask] for (a,b) in zip(fields,background)) ||
            error("the exterior model changed in $name")
        csv(joinpath(dir,"inversion3d_$(name)_map.csv"),[(;ix=I[1],iy=I[2],iz=I[3],eps_inf=m.eps_inf[I],
                sigma_Spm=m.sigma[I],deps1=m.strengths[1][I],tau1_s=m.relaxation_times[1][I],
                deps2=m.strengths[2][I],tau2_s=m.relaxation_times[2][I],
                target=ctx.true_support[I],estimated_support=isnothing(estimated_support) ? missing : estimated_support[I])
                for I in findall(ctx.mask)])
        m.strengths[2]==host.strengths[2] && m.relaxation_times[2]==host.relaxation_times[2] ||
            error("this experiment keeps the second pole fixed throughout the grid")
        f,held_pred=apply(ctx,tr,m),apply(ctx,te,m)
        err=band_errors(f,train,baseline,tr.bands)
        test=band_errors(held_pred,held,heldbase,te.bands)
        vertical=[i for i in eachindex(te.sources) if te.sources[i].component===:Ez]
        verr=band_errors(held_pred,held,heldbase,[[v] for v in vertical])
        target=ctx.true_support; outside=ctx.mask .& .!target
        contrast(property,bg)=mean((property-bg)[target])-mean((property-bg)[outside])
        row=(;case=name,nx=ctx.grid.nx,ny=ctx.grid.ny,nz=ctx.grid.nz,
             dx_m=ctx.grid.spacing[1],dy_m=ctx.grid.spacing[2],dz_m=ctx.grid.spacing[3],
             dt_s=ctx.grid.dt,npoles=2,fitting_backend=isnothing(backend) ? "native" : string(nameof(typeof(backend))),
             fitting_precision=string(GPRADFWI._field_precision(backend)),scoring_precision="Float64",
             training_positions=length(ctx.train),heldout_positions=length(ctx.held),
             receivers_per_shot=length(ctx.receivers),search_voxels=count(ctx.mask),target_voxels=count(target),
             supplied_target_support=known_support,
             spatial_prior=known_support ? "true_support" : (startswith(name,"fitted_geometry") ? "ellipsoid_then_free_boundary" : "voxel_search_box"),
             first_pole=endswith(name,"oracle_poles") ? "specified_true_3d_map" : (endswith(name,"host_poles") ? "specified_host" : "fitted"),
             second_pole="specified_host",fitted_frequencies_hz=join(round.(Int,ctx.frequencies[fitbands]),'+'),
             fitted_gathers=length(fitbands)*length(ctx.train),
             fitted_train_relative=sqrt(mean(abs2,err[fitbands])),all_band_train_relative=sqrt(mean(abs2,err)),
             heldout_relative=sqrt(mean(abs2,test)),heldout_vertical_relative=sqrt(mean(abs2,verr)),
             true_eps_contrast=contrast(truth.eps_inf,host.eps_inf),est_eps_contrast=contrast(m.eps_inf,host.eps_inf),
             true_sigma_contrast_Spm=contrast(truth.sigma,host.sigma),est_sigma_contrast_Spm=contrast(m.sigma,host.sigma),
             true_target_eps=mean(truth.eps_inf[target]),est_target_eps=mean(m.eps_inf[target]),
             true_target_strength=mean(truth.strengths[1][target]),est_target_strength=mean(m.strengths[1][target]),
             true_target_tau_ns=1e9*mean(truth.relaxation_times[1][target]),est_target_tau_ns=1e9*mean(m.relaxation_times[1][target]),
             true_target_sigma_Spm=mean(truth.sigma[target]),est_target_sigma_Spm=mean(m.sigma[target]),
             eps_rmse=sqrt(mean(abs2,m.eps_inf[ctx.mask]-truth.eps_inf[ctx.mask])),
             sigma_rmse_Spm=sqrt(mean(abs2,m.sigma[ctx.mask]-truth.sigma[ctx.mask])),
             material_rank=rank,scaled_material_condition=condition,
             support_iou=isnothing(estimated_support) ? missing : count(estimated_support .& target)/count(estimated_support .| target))
        push!(rows,row)
        csv(joinpath(dir,"inversion3d_$(name)_metrics.csv"),[row])
        csv(joinpath(dir,selection=="all" ? "inversion3d.csv" : "inversion3d_$(selection).csv"),rows)
        println(row); flush(stdout)
    end
    nominal=2:2
    ids=tr.bands[2]
    seed_image=nothing
    if selection in ("field","geometry","all")
        for (name,poles) in (("cellwise_host_poles",host),("cellwise_oracle_poles",truth))
            name=="cellwise_oracle_poles" && selection=="geometry" && continue
            start=DebyeModel3D(host.eps_inf,host.sigma;strengths=poles.strengths,relaxation_times=poles.relaxation_times)
            # Source weights sum the nominal-band waveform energy to one for the initial host.
            r=run_fwi3d(ctx.grid,start,tr.sources[ids],tr.receivers[ids],tr.waves[ids],train[ids],ctx.mask;
                param_type=:both,max_iter=25,eps_scale=4.,sigma_scale=.006,
                shot_weights=weights[ids].^2,lambda=1e-4,lambda_sigma=5e1,backend,verbose=false)
            name=="cellwise_host_poles" && (seed_image=r.eps_inf_est)
            if selection!="geometry"
                csv(joinpath(dir,"inversion3d_$(name)_history.csv"),[(;iter=i-1,total=r.loss_history[i],
                    data=r.loss_data_history[i],reg_eps=r.loss_reg_eps_history[i],reg_sigma=r.loss_reg_sigma_history[i])
                    for i in eachindex(r.loss_history)])
                score(name,r.model,nominal,false,missing,missing)
            end
        end
    end
    if selection in ("material","all")
        # Invert the first pole independently per voxel. The second pole at
        # its specified host value gives the same physics as the geometry fits.
        d2=only(unique(host.strengths[2][ctx.mask])); t2=only(unique(host.relaxation_times[2][ctx.mask]))
        r=run_fwi3d(ctx.grid,host,tr.sources,tr.receivers,tr.waves,train,ctx.mask;
             param_type=:material,max_iter=25,eps_scale=4.,sigma_scale=.006,
             strength_bounds=((.05,d2),(25.,d2)),tau_bounds=((.04e-9,t2),(2e-9,t2)),
             strength_scales=(3.,1.),tau_scales=(.3e-9,1e-9),lambda=1e-4,lambda_sigma=5e1,
             lambda_strength=(1e-4*(4/3)^2,0.),lambda_tau=(1e-4*(4/.3e-9)^2,0.),
             shot_weights=weights.^2 ./length(tr.bands),backend,verbose=false)
        csv(joinpath(dir,"inversion3d_cellwise_four_properties_history.csv"),
            [(;iter=i-1,total=r.loss_history[i],data=r.loss_data_history[i]) for i in eachindex(r.loss_history)])
        score("cellwise_four_properties",r.model,1:3,false,missing,missing)
    end
    if selection in ("support","all")
        foreground=ctx.true_support
        x0=[mean(a[foreground]) for a in (host.eps_inf,host.strengths[1],host.relaxation_times[1],host.sigma)]
        lo=[1.,.05,.04e-9,0.]; hi=[25.,25.,2e-9,.08]; scales=[4.,3.,.3e-9,.006]
        trace(a)=weighted_traces(a,baseline,weights)
        data=trace(train)
        fd_step=GPRADFWI._field_precision(backend)===Float32 ? cbrt(Float64(eps(Float32))) : 2e-4
        for (name,active) in (("support_host_poles",[1,4]),("support_four_properties",collect(1:4)))
            function expand(z)
                x=copy(x0); x[active]=z
                inclusion(ctx,x;fit_poles=length(active)==4)
            end
            pred(z)=trace(apply(ctx,tr,expand(z);backend))
            fit,loss=TraceFit.fit_traces(pred,data,x0[active],scales[active],lo[active],hi[active];
                                         max_iter=22,ridge=1e-4,h=fd_step)
            _,J=TraceFit.trace_jacobian(pred,fit,scales[active],lo[active],hi[active];h=fd_step)
            s=svdvals(J); rank=count(>(maximum(size(J))*eps(Float64)*first(s)),s)
            csv(joinpath(dir,"inversion3d_$(name)_history.csv"),[(;iter=i-1,data=loss[i]) for i in eachindex(loss)])
            score(name,expand(fit),1:3,true,rank,rank==length(active) ? first(s)/last(s) : Inf,ctx.true_support)
        end
    end
    if selection in ("geometry","all")
        r=fit_geometry(ctx.grid,host,ctx.mask,seed_image,tr,train,baseline,weights;backend)
        csv(joinpath(dir,"inversion3d_fitted_geometry_four_properties_history.csv"),r.history)
        csv(joinpath(dir,"inversion3d_fitted_geometry_shape.csv"),
            [(;coordinate=name,initial=r.initial[i],estimate=r.geometry[i]) for (i,name) in pairs(SHAPE_COORDINATES)])
        score("fitted_geometry_four_properties",r.model,1:3,false,r.rank,r.condition,r.support)
    end
    return rows
end

function rows_from_csv(path)
    lines=readlines(path)
    cols=Tuple(Symbol.(split(first(lines),',')))
    [NamedTuple{cols}(Tuple(split(s,','))) for s in lines[2:end]]
end

const CASES=("cellwise_host_poles","cellwise_oracle_poles","cellwise_four_properties",
             "support_host_poles","support_four_properties","fitted_geometry_four_properties")
const SHAPE_COORDINATES=("center_x","center_y","center_z","radius_x","radius_y","radius_z","shear_yx","shear_zx","shear_zy")

function validate_replay_setup(ctx,row)
    case=row.case
    case in CASES || error("unknown 3D inversion case $case")
    known_support=case in ("support_host_poles","support_four_properties")
    bands=case in ("cellwise_host_poles","cellwise_oracle_poles") ? (2:2) : eachindex(ctx.frequencies)
    spatial=known_support ? "true_support" : (case=="fitted_geometry_four_properties" ? "ellipsoid_then_free_boundary" : "voxel_search_box")
    first_pole=case=="cellwise_oracle_poles" ? "specified_true_3d_map" :
               (case in ("support_host_poles","cellwise_host_poles") ? "specified_host" : "fitted")
    labels=(;supplied_target_support=string(known_support),spatial_prior=spatial,
            first_pole,second_pole="specified_host",scoring_precision="Float64",
            fitted_frequencies_hz=join(round.(Int,ctx.frequencies[bands]),'+'))
    for (key,value) in pairs(labels)
        getproperty(row,key)==value || error("incorrect $case metadata $key")
    end
    counts=(;nx=ctx.grid.nx,ny=ctx.grid.ny,nz=ctx.grid.nz,npoles=length(ctx.host.strengths),
            training_positions=length(ctx.train),heldout_positions=length(ctx.held),
            search_voxels=count(ctx.mask),target_voxels=count(ctx.true_support),
            receivers_per_shot=length(ctx.receivers),fitted_gathers=length(ctx.train)*length(bands))
    for (key,value) in pairs(counts)
        parse(Int,getproperty(row,key))==value || error("incorrect $case metadata $key")
    end
    eps_target,strength,tau,sigma_target=ctx.foreground
    truths=(;dx_m=ctx.grid.spacing[1],dy_m=ctx.grid.spacing[2],dz_m=ctx.grid.spacing[3],dt_s=ctx.grid.dt,
            true_eps_contrast=mean(eps_target .- ctx.host.eps_inf[ctx.true_support]),
            true_sigma_contrast_Spm=mean(sigma_target .- ctx.host.sigma[ctx.true_support]),
            true_target_eps=eps_target,true_target_strength=strength,true_target_tau_ns=1e9*tau,true_target_sigma_Spm=sigma_target)
    for (key,value) in pairs(truths)
        isapprox(parse(Float64,getproperty(row,key)),value;rtol=32eps(Float64),atol=0) ||
            error("incorrect $case metadata $key")
    end
    return bands
end

function replay(dir;assemble=false)
    recorded=map(CASES) do case
        row=only(rows_from_csv(joinpath(dir,"inversion3d_$(case)_metrics.csv")))
        row.case==case || error("wrong case label in $case metrics")
        history=rows_from_csv(joinpath(dir,"inversion3d_$(case)_history.csv"))
        isempty(history) && error("empty 3D optimization history for $case")
        key=hasproperty(first(history),:loss) ? :loss : (hasproperty(first(history),:total) ? :total : :data)
        all(r->isfinite(parse(Float64,getproperty(r,key))),history) || error("nonfinite $case history")
        isfile(joinpath(dir,"inversion3d_$(case)_map.csv")) || error("3D map missing for $case")
        row
    end
    if !assemble
        combined=rows_from_csv(joinpath(dir,"inversion3d.csv"))
        length(combined)==length(CASES) && Set(getproperty.(combined,:case))==Set(CASES) ||
            error("combined 3D results must contain all six distinct cases")
        for row in combined
            row==recorded[only(findall(==(row.case),CASES))] || error("combined and individual $(row.case) metrics differ")
        end
    end
    shape=rows_from_csv(joinpath(dir,"inversion3d_fitted_geometry_shape.csv"))
    Tuple(getproperty.(shape,:coordinate))==SHAPE_COORDINATES &&
        all(r->isfinite(parse(Float64,r.initial)) && isfinite(parse(Float64,r.estimate)),shape) ||
        error("missing or invalid 3D contour coordinates")
    ctx=problem(); host=ctx.host; reference=inclusion(ctx,ctx.foreground;fit_poles=true)
    fitted_bands=map(row->validate_replay_setup(ctx,row),recorded)
    tr=acquisition(ctx,ctx.train); te=acquisition(ctx,ctx.held)
    train,train_bg=apply(ctx,tr,reference),apply(ctx,tr,host)
    held,held_bg=apply(ctx,te,reference),apply(ctx,te,host)
    # Preserve rank/condition from the original trace-Jacobian calculation.
    # Recompute waveform scores directly from the stored voxel fields.
    table=NamedTuple[]
    for (case,row,indices) in zip(CASES,recorded,fitted_bands)
        mrows=rows_from_csv(joinpath(dir,"inversion3d_$(case)_map.csv"))
        seen=falses(size(ctx.mask)); support=falses(size(ctx.mask))
        e,s,d1,d2,t1,t2=map(copy,(host.eps_inf,host.sigma,host.strengths...,host.relaxation_times...))
        for r in mrows
            I=CartesianIndex(parse(Int,r.ix),parse(Int,r.iy),parse(Int,r.iz))
            ctx.mask[I] && !seen[I] || error("invalid/repeated voxel at $I")
            seen[I]=true
            parse(Bool,r.target)==ctx.true_support[I] || error("incorrect target label at $I")
            e[I],s[I],d1[I],d2[I],t1[I],t2[I]=parse.(Float64,(r.eps_inf,r.sigma_Spm,r.deps1,r.deps2,r.tau1_s,r.tau2_s))
            if r.estimated_support!="missing"
                support[I]=parse(Bool,r.estimated_support)
            elseif !startswith(case,"cellwise")
                error("support classification missing at $I in $case")
            end
        end
        seen==ctx.mask || error("incomplete 3D model")
        d2==host.strengths[2] && t2==host.relaxation_times[2] || error("the specified fixed second pole changed in $case")
        if row.first_pole!="fitted"
            fixed=row.first_pole=="specified_host" ? host : reference
            d1==fixed.strengths[1] && t1==fixed.relaxation_times[1] || error("the specified fixed first pole changed in $case")
        end
        m=DebyeModel3D(e,s;strengths=(d1,d2),relaxation_times=(t1,t2))
        trpred=apply(ctx,tr,m); tepred=apply(ctx,te,m)
        trainerr=band_error_ratios(trpred,train,train_bg,tr.bands)
        testerr=band_error_ratios(tepred,held,held_bg,te.bands)
        vertical=findall(s->s.component===:Ez,te.sources)
        check(key,value)=isapprox(parse(Float64,getproperty(row,key)),value;rtol=2e-8,atol=1e-9) ||
                         error("$case $key disagrees with native replay")
        check(:fitted_train_relative,sqrt(mean(trainerr[indices])))
        check(:all_band_train_relative,sqrt(mean(trainerr)))
        check(:heldout_relative,sqrt(mean(testerr)))
        check(:heldout_vertical_relative,sqrt(mean(band_error_ratios(tepred,held,held_bg,[[k] for k in vertical]))))
        for (key,field,bg) in ((:est_eps_contrast,e,host.eps_inf),(:est_sigma_contrast_Spm,s,host.sigma))
            anomaly=field-bg
            check(key,mean(anomaly[ctx.true_support])-mean(anomaly[ctx.mask .& .!ctx.true_support]))
        end
        check(:est_target_eps,mean(e[ctx.true_support]))
        check(:est_target_sigma_Spm,mean(s[ctx.true_support]))
        check(:est_target_strength,mean(d1[ctx.true_support]))
        check(:est_target_tau_ns,1e9*mean(t1[ctx.true_support]))
        check(:eps_rmse,sqrt(mean(abs2,e[ctx.mask]-reference.eps_inf[ctx.mask])))
        check(:sigma_rmse_Spm,sqrt(mean(abs2,s[ctx.mask]-reference.sigma[ctx.mask])))
        iou=any(support) ? count(support .& ctx.true_support)/count(support .| ctx.true_support) : missing
        if startswith(case,"cellwise")
            row.support_iou=="missing" && !any(support) || error("unexpected support for a cellwise fit")
        else
            inferred=(e.!=host.eps_inf) .| (s.!=host.sigma) .| (d1.!=host.strengths[1]) .| (t1.!=host.relaxation_times[1])
            inferred==support || error("material maps disagree with the saved $case support")
            startswith(case,"support_") && support!=ctx.true_support && error("supplied support changed in $case")
            check(:support_iou,iou)
        end
        push!(table,row)
        println("Native 3D replay verified $case")
    end
    assemble && csv(joinpath(dir,"inversion3d.csv"),table)
    return table
end

function main(args=ARGS)
    length(args) in 1:3 || throw(ArgumentError("supply output directory, optional backend and case group"))
    mode=get(args,3,"all")
    mode in ("assemble","replay") && return replay(args[1];assemble=mode=="assemble")
    device=get(args,2,"cpu")
    b=if device=="cuda"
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
    Base.invokelatest(generate,args[1];backend=b,selection=get(args,3,"all"))
end

end
if abspath(PROGRAM_FILE)==@__FILE__
    Inversion3DExample.main()
end
