# Central-difference checks of three 2D derivatives computed with reverse-mode AD. Test the
# gradient of the two-pole solver with respect to eps_inf, and the gradient of the
# single-pole solver with respect to pole strength and relaxation time (with eps_inf and
# conductivity for comparison). One shot of the primary problem at the host model. For each
# property the cells of the window change along a seeded random direction in proportion to
# their values, and the directional derivative of the data misfit is compared with central
# differences for a series of relative steps.
include("common.jl")
ctx = Primary.build_full_domain_context()
host = Primary.build_initial_model(ctx)
shot = (length(ctx.configs) + 1) ÷ 2
cfg, w = ctx.configs[shot], ctx.src_waveforms[shot]
mask = ctx.param_mask
const STEPS = (1e-3, 5e-4, 1e-4, 1e-5)

rows = NamedTuple[]
function check!(solver, property, derivative, misfit)
    errors = map(STEPS) do h
        fd = (misfit(h) - misfit(-h)) / 2h
        error = abs(derivative - fd) / abs(fd)
        push!(rows, (; solver, property, relative_step=h, ad_directional=derivative, fd_directional=fd,
                       relative_error=error))
        error
    end
    # The error of a central difference falls fourfold when the step halves, until rounding
    # takes over; a wrong gradient leaves an error that does not fall.
    minimum(errors) < 1e-6 || error("the $property gradient of the $solver solver disagrees with central differences")
    return errors
end
direction(values, seed) = values .* (2 .* rand(MersenneTwister(seed), length(values)) .- 1)

# Single-pole solver, all four Debye properties (debye_gradient).
obs = ctx.obs_datas_clean[shot]
gradient = debye_gradient(cfg, obs, w, host..., mask).gradient
for (k, property) in enumerate((:eps_inf, :deps, :tau, :sigma))
    d = direction(host[k][mask], 1000 + k)
    function misfit(h)
        model = map(copy, host)
        model[k][mask] .+= h .* d
        return compute_misfit(run_forward!(cfg, model..., w), obs)
    end
    check!("single_pole", property, dot(getproperty(gradient, property), d), misfit)
end

# Two-pole solver, eps_inf (checkpointed_gradient for a multi-pole medium).
medium = pole_maps(ctx, false)
obs2 = run_forward_multipole!(cfg, ctx.eps_inf_true, pole_maps(ctx, true), ctx.sigma_true, w)
x = host[1][mask]
d = direction(x, 2000)
gradient2 = checkpointed_gradient(x, cfg, obs2, w, host[1], medium, host[4], mask).gradient
check!("two_pole", :eps_inf, dot(gradient2, d),
       h -> multipole_forward_misfit_eps(x .+ h .* d, cfg, obs2, w, host[1], medium, host[4], mask))

write_rows(joinpath(DATA, "gradient_checks.csv"), rows;
           comment=provenance() * "; shot $shot of the primary problem at the host model, $(count(mask)) cells")
foreach(println, rows)
