# figure_evidence_begin
# figure_outputs: fig_noise.pdf
# evidence_min_rows: 60
# evidence_density_justification: sixty noisy inversions, ten seeds at each of six noise levels, one row each in data/noise_summary.csv (gathered from data/noise_runs), resolve the noise level at which the image fails; the noise-free inversion and the host model give the reference lines.
# evidence_sources: noise_summary.csv
# evidence_aux_sources: primary_summary.csv, primary_maps.csv
# figure_evidence_end
# figure_evidence_begin
# figure_outputs: fig_convergence.pdf
# evidence_min_rows: 179
# evidence_density_justification: seven convergence histories of 178 to 300 iterations, one row per iteration and one for the starting model, resolve where the data misfit of each inversion stalls.
# evidence_sources: primary_history.csv, two_targets_convergence.csv, twopole_two_pole_history.csv, background_estimated_host_history.csv, twopole_one_pole_history.csv, background_wrong_host_history.csv, physics_effective_history.csv
# figure_evidence_end
# Data misfit of the 2D inversions, and the primary inversion with noisy data.
using PlotlySupply
# Figures go to the folder figs next to scripts/; GPR_FIGS names another folder.
const FIGS = normpath(get(ENV, "GPR_FIGS", joinpath(@__DIR__, "..", "..", "figs")))
mkpath(FIGS)
include("style.jl")

history(name) = (h = table(joinpath(DATA, name)); (iteration=h.iteration, misfit=h.data ./ first(h.data)))
# Model classes that contain the truth, then the three that do not.
# The names of the table of inversions of the manuscript.
curves = [("Primary problem", "primary_history.csv", BLACK, "solid"),
          ("Two targets", "two_targets_convergence.csv", BLUE, "dash"),
          ("Two-pole medium", "twopole_two_pole_history.csv", GREEN, "dashdot"),
          ("Estimated host model", "background_estimated_host_history.csv", PURPLE, "dot"),
          ("Two-pole data, one-pole model", "twopole_one_pole_history.csv", VERMILION, "solid"),
          ("Wrong host model", "background_wrong_host_history.csv", ORANGE, "dash"),
          ("Non-dispersive host", "physics_effective_history.csv", GREY, "dashdot")]

convergence = styled() do
    sf = subplots(1, 1; sync=false, width=FULL, height=0.5FULL)
    for (name, file, color, dash) in curves
        h = history(file)
        plot_scatter!(sf, h.iteration, h.misfit; row=1, col=1, color, dash, legend=math(words(name)), yscale="log",
            xlabel=label("Iteration"), ylabel=label("Normalized data misfit"), yrange=(0.001, 1.6))
    end
    yticks!(sf, decades(-3, 0)...; row=1, col=1)
    # Between the curves that stall and those that fall: no curve enters this band after iteration 100.
    boxed_legend!(sf; row=1, col=1, position=(0.99, 0.615))
    set_legend!(sf; row=1, col=1, xanchor="right", yanchor="middle", ncols=2)
    tags!(sf, 'a':'a')
    sf
end
math_ticks!(convergence)
PlotlySupply.relayout!(convergence; margin_b=44)
savefig(convergence, joinpath(FIGS, "fig_convergence.pdf"))

# One row per noisy inversion (scripts/data_generation/collect_noise_runs.jl).
runs = table(joinpath(DATA, "noise_summary.csv"))
snr = runs.snr_db
levels = sort(unique(snr))
primary = table(joinpath(DATA, "primary_summary.csv"))
ad_row = only(findall(==("checkpointed_ad"), primary.gradient))
clean = map(column -> column[ad_row], primary)
maps = table(joinpath(DATA, "primary_maps.csv"))
window = maps.in_window .== 1
host_rmse = sqrt(sum(abs2, (maps.eps_host .- maps.eps_true)[window]) / count(window))
mean_at(values) = [sum(values[snr .== l]) / count(==(l), snr) for l in levels]

noise = styled() do
    sf = subplots(1, 2; sync=false, width=FULL, height=0.34FULL, horizontal_spacing=0.11)
    panels = ((1, runs.contrast_recovery_pct, clean.contrast_recovery_pct,
               label("Contrast recovery"; unit=raw"\%")),
              (2, runs.rmse, clean.rmse, label("Permittivity RMSE")))
    for (col, values, reference, ylabel) in panels
        named(text) = col == 1 ? math(words(text)) : ""
        plot_scatter!(sf, snr, values; row=1, col, mode="markers", marker_symbol="circle-open", marker_size=OPEN_MARKER,
            color=GREY, legend=named("Realizations"), showlegend=col == 1, xlabel=label("SNR"; unit="dB"), ylabel)
        plot_scatter!(sf, levels, mean_at(values); row=1, col, mode="lines+markers", marker_symbol="circle",
            marker_size=MARKER, color=BLUE, dash="solid", legend=named("Mean"), showlegend=col == 1)
        plot_scatter!(sf, [extrema(levels)...], [reference, reference]; row=1, col, color=BLACK, dash="dot",
            legend=named("Noise-free"), showlegend=col == 1)
    end
    plot_scatter!(sf, [extrema(levels)...], [host_rmse, host_rmse]; row=1, col=2, color=VERMILION, dash="dash",
        legend=math(words("Host model")))
    # Below the points of the high signal-to-noise levels, where no seed falls.
    boxed_legend!(sf; row=1, col=1, position=:bottomright)
    set_legend!(sf; row=1, col=1, ncols=2)
    # Above the points of the high signal-to-noise levels, clear of both reference lines.
    boxed_legend!(sf; row=1, col=2, position=:topright)
    tags!(sf, 'b':'c')
    sf
end
math_ticks!(noise)
PlotlySupply.relayout!(noise; margin_b=44)
savefig(noise, joinpath(FIGS, "fig_noise.pdf"))
