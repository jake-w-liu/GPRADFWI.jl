# The two 3D scenes of the manuscript. Both have the two-layer Debye host of
# the 2D primary problem below a layer of air and are surveyed from the surface.
using GPRADFWI, LinearAlgebra

# A scene with voxel indices along x, y and depth. `inside(I)` tells whether
# voxel I belongs to the target, `window` holds the index ranges of the
# inversion window, and the wavelet is a Ricker pulse of centre frequency `fc`.
function layered_scene(; dims, spacing, surface, interface, antenna, inside, window, sources, receivers,
                       fc, steps=nothing, duration=nothing, moment=1e-3)
    layer1 = (4.0, 4.0, 0.3e-9, 0.005)         # eps_inf, pole strength, relaxation time [s], sigma [S/m]
    layer2 = (6.0, 12.0, 1.0e-9, 0.02)
    filling = (15.0, 10.0, 0.5e-9, 0.001)
    grid = YeeGrid3D(dims...; spacing, npml=10)
    nt = isnothing(steps) ? ceil(Int, duration / grid.dt) : steps
    maps = (ones(dims), zeros(dims), fill(layer1[3], dims), zeros(dims))
    target = falses(dims)
    for I in CartesianIndices(dims)
        layer = I[3] >= interface ? layer2 : I[3] >= surface ? layer1 : nothing
        isnothing(layer) || foreach((m, v) -> m[I] = v, maps, layer)
        target[I] = inside(I)
    end
    model(m) = DebyeModel3D(m[1], m[4]; strengths=(m[2],), relaxation_times=(m[3],))
    truth = map(copy, maps)
    foreach((m, v) -> m[target] .= v, truth, filling)
    mask = falses(dims)
    mask[window...] .= true
    t = ((1:nt) .- 0.5) .* grid.dt
    a = (pi * fc .* (t .- 1.5 / fc)) .^ 2
    wave = moment .* (1 .- 2 .* a) .* exp.(-a)
    return (; grid, host=model(maps), truth=model(truth), target, window=mask, sources, receivers, wave,
            spacing, surface, interface, antenna, centre_frequency=fc)
end

# A dispersive cylinder of finite length that is oblique to the acquisition
# lines, so no vertical section through it is a 2D problem: the scene of the
# 3D inversion.
function cylinder3d_scene()
    centre, half_length, radius = (50.5, 40.5, 33.5), 12.0, 4.0
    axis = (cosd(30), sind(30), 0.0)
    function inside(I)
        d = Tuple(I) .- centre
        along = sum(d .* axis)
        return abs(along) <= half_length && norm(d .- along .* axis) <= radius
    end
    antenna = 16
    sources = [YeePoint3D(26, 24, antenna, :Ey), YeePoint3D(74, 24, antenna, :Ex), YeePoint3D(26, 56, antenna, :Ex),
               YeePoint3D(74, 56, antenna, :Ey), YeePoint3D(50, 40, antenna, :Ey)]
    receivers = [YeePoint3D(i, j, antenna, c) for i in 16:4:84 for j in 16:4:64 for c in (:Ex, :Ey)]
    s = layered_scene(; dims=(100, 80, 64), spacing=0.01, surface=18, interface=46, antenna, inside,
                      window=(28:73, 24:57, 22:44), sources, receivers, fc=400e6, steps=560)
    all(s.window[s.target]) || error("the window must contain the target")
    return s
end

# The 2D primary problem (full_domain_problem.jl) extended along a second
# horizontal axis: the same cells, layers, antenna height and record length,
# the target as a cylinder along y, and a window around its middle. It is the
# scene on which the cost of a gradient is measured at the size of a survey.
function extruded3d_scene()
    antenna = 20
    sources = [YeePoint3D(i, 85, antenna, :Ey) for i in (30, 65, 100, 135, 170)]
    receivers = [YeePoint3D(i, j, antenna, :Ey) for i in 13:4:187 for j in 13:9:157]
    return layered_scene(; dims=(200, 170, 170), spacing=0.005, surface=25, interface=146, antenna,
                         inside=I -> (I[1] - 100)^2 + (I[3] - 105)^2 <= 10^2,
                         window=(75:125, 65:105, 85:125), sources, receivers, fc=500e6, duration=12e-9)
end
