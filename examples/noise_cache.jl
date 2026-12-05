using FileWatching

const CLEAN_CACHE_HEADER = "# Cached clean-reference metrics + centerline profile (resume aid)"
const CLEAN_CONVERGENCE_COLUMNS = "iteration,loss,grad_norm"
const LIVE_RECORD_COLUMNS = "snr_db,seed_id,snr_actual_db,runtime_s,accepted_iterations,loss_initial,loss_final,loss_reduction_pct,rmse,peak_true,peak_est,peak_recovery_pct"
const SEED_SCALARS = ("snr_actual","runtime_s","rmse","peak_true","peak_est","recovery","reduction")

function _atomic_write(writer, path)
    tmp, io = mktemp(dirname(abspath(path)))
    try
        writer(io)
        close(io)
        chmod(tmp, isfile(path) ? filemode(path) & 0o777 : 0o644)
        Base.Filesystem.rename(tmp,path)
    finally
        isopen(io) && close(io)
        isfile(tmp) && rm(tmp)
    end
end

noise_lock_path(directory) = joinpath(directory,".fwi_noisy_multiseed.pid")
function with_noise_lock(f, directory; stale_age=300.0, refresh=60.0)
    mkpath(directory)
    return FileWatching.Pidfile.mkpidlock(f,noise_lock_path(directory);wait=false,stale_age,refresh)
end

function parse_noise_schedule(levels, seeds)
    snrs = parse.(Int, strip.(split(levels,',')))
    allunique(snrs) || throw(ArgumentError("SNR levels must be unique"))
    n = parse(Int,seeds)
    n >= 2 || throw(ArgumentError("sample standard deviations require at least two seeds"))
    return snrs,n
end

# Histories are padded only after the last accepted iterate.
function _accepted_loss_iterations(loss)
    isempty(loss) && return nothing
    all(f -> isfinite(f) && f >= 0,loss) || return nothing
    last = 0
    for k in 2:length(loss)
        if loss[k] < loss[k-1] && last == k-2
            last += 1
        elseif loss[k] != loss[k-1]
            return nothing
        end
    end
    return last
end

function _valid_recovery(rmse, peak_true, peak_est, recovery, reduction, profile)
    # The archived survey uses permittivity bounds [1,25] over the inversion region.
    return rmse >= 0 && peak_true > 0 && 1 <= peak_est <= 25 &&
           0 <= reduction <= 100 && all(v -> 1 <= v <= peak_est + 1e-9, profile) &&
           isapprox(recovery,100*peak_est/peak_true;rtol=1e-10)
end

function load_clean_convergence(path,max_iter,reduction)
    isfile(path) || return nothing
    rows = readlines(path)
    length(rows) >= 3 || return nothing
    rows[1] == "# Full-domain clean reference (Fig. 7 setup), max_iter=$max_iter" || return nothing
    rows[2] == CLEAN_CONVERGENCE_COLUMNS || return nothing
    losses = Float64[]
    for row in rows[3:end]
        fields = split(row,',')
        length(fields) == 3 || return nothing
        iter,loss,grad = tryparse(Int,fields[1]),tryparse(Float64,fields[2]),tryparse(Float64,fields[3])
        iter == length(losses) && iter <= max_iter || return nothing
        loss !== nothing && grad !== nothing && isfinite(grad) && grad >= 0 || return nothing
        push!(losses,loss)
    end
    _accepted_loss_iterations(losses) == length(losses)-1 && first(losses)>0 || return nothing
    isapprox(100*(1-last(losses)/first(losses)),reduction;atol=1e-8) || return nothing
    return (n_iter=length(losses)-1,loss=losses)
end

function load_seed_cache_for_run(path,n_loss,n_profile,db,seed,replay)
    cache = load_seed_cache(path,n_loss,n_profile,db,seed)
    replay && isnothing(cache) && error("missing or invalid seed cache: $path")
    return cache
end

function _cached_record(c,db,seed)
    s = c.scalars
    return (snr_db=db,seed_id=seed,snr_actual_db=s["snr_actual"],runtime_s=s["runtime_s"],
            accepted_iterations=c.n_iter,loss_initial=first(c.loss),loss_final=last(c.loss),
            loss_reduction_pct=s["reduction"],rmse=s["rmse"],peak_true=s["peak_true"],
            peak_est=s["peak_est"],peak_recovery_pct=s["recovery"])
end

function _write_records(path,records)
    _atomic_write(path) do io
        println(io,"# Multi-seed noisy FWI records (full-domain setup)")
        println(io,LIVE_RECORD_COLUMNS)
        for r in records
            @printf(io,"%d,%d,%.6f,%.6f,%d,%.12e,%.12e,%.6f,%.6f,%.6f,%.6f,%.6f\n",
                    r.snr_db,r.seed_id,r.snr_actual_db,r.runtime_s,r.accepted_iterations,
                    r.loss_initial,r.loss_final,r.loss_reduction_pct,r.rmse,
                    r.peak_true,r.peak_est,r.peak_recovery_pct)
        end
    end
end

function _read_scheduled_records(directory,levels,seeds,n_loss,n_profile; required)
    records = NamedTuple[]
    for db in levels, s in 1:seeds
        seed = 10000 + 100db + s
        path = seed_cache_path(directory,db,seed)
        c = load_seed_cache_for_run(path,n_loss,n_profile,db,seed,required)
        isnothing(c) || push!(records,_cached_record(c,db,seed))
    end
    return records
end

function validate_required_seed_caches(directory,levels,seeds,n_loss,n_profile)
    _read_scheduled_records(directory,levels,seeds,n_loss,n_profile;required=true)
    return nothing
end

function rebuild_live_records!(directory,levels,seeds,n_loss,n_profile)
    records = _read_scheduled_records(directory,levels,seeds,n_loss,n_profile;required=false)
    _write_records(joinpath(directory,"fwi_noisy_multiseed_records_live.csv"),records)
end
