# How much of the data each property of the target explains: the data misfit
# of the true model with one target property replaced by its host value.
include("common.jl")
ctx = Primary.build_full_domain_context()
host = Primary.build_initial_model(ctx)
truth = (ctx.eps_inf_true, ctx.deps_true, ctx.tau_true, ctx.sigma_true)
target = ctx.eps_inf_true .!= host[1]
forward(m) = run_forward_survey(ctx.configs, ctx.src_waveforms, m...)
host_traces = forward(host)
data_loss(traces) = sum(k -> compute_misfit(traces[k], ctx.obs_datas_clean[k]), eachindex(ctx.configs))
all_host = data_loss(host_traces)
names = ("eps_inf", "strength", "tau", "sigma")
units = ("dimensionless", "dimensionless", "s", "S/m")
rows = map(eachindex(names)) do p
    maps = map(copy, truth)
    maps[p][target] .= host[p][target]
    value = data_loss(forward(maps))
    (; replaced=names[p], unit=units[p], true_value=only(unique(truth[p][target])), host_value=only(unique(host[p][target])),
       data_misfit=value, fraction_of_host_misfit=value / all_host)
end
poles = map(copy, truth)
poles[2][target] .= host[2][target]
poles[3][target] .= host[3][target]
both = data_loss(forward(poles))
push!(rows, (; replaced="strength_and_tau", unit="none", true_value=NaN, host_value=NaN, data_misfit=both,
               fraction_of_host_misfit=both / all_host))
write_rows(joinpath(DATA, "sensitivity.csv"), rows; comment=provenance() * "; data misfit of the host model $(all_host)")
foreach(println, rows)

# The same budget for the two-target scene: the host model with one target
# inserted, scored against the host-model data, for all four properties of the
# target and for its permittivity contrast alone.
scene = two_target_scene(ctx, host)
signal(m) = sum(compute_misfit(a, b) for (a, b) in zip(forward(m), host_traces))
signals = map(scene.targets) do t
    cells = scene.cells(t)
    full, permittivity = map(copy, host), map(copy, host)
    for (k, property) in enumerate(full)
        property[cells] .= scene.truth[k][cells]
    end
    permittivity[1][cells] .= scene.truth[1][cells]
    (; target=t.name, cells=count(cells), data_misfit=signal(full), eps_inf_alone=signal(permittivity))
end
write_rows(joinpath(DATA, "two_targets_signal.csv"), collect(signals);
           comment=provenance() * "; data misfit of the host model with both targets $(signal(scene.truth))")
foreach(println, signals)
