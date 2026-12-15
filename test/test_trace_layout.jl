using Test, GPRADFWI, Enzyme

# Observe which layout the trace loop passes to the step, independently of
# timing and of whether LLVM vectorizes a particular strip width.
mutable struct _StripProbe
    Ez::Matrix{Float64}
    layout::Symbol
end
for step in (:_wave_step!, :_multipole_step!)
    @eval function GPRADFWI.$step(s::_StripProbe, dc, profiles, c, sample, pol,
                                  layout::Val{L}=GPRADFWI._COLUMNS) where L
        s.layout = L
        return nothing
    end
end

@testset "Native trace loops visit the x-strips by rows" begin
    G = GPRADFWI
    c = create_config(nx=16, ny=14, nt=5, npml=3, dx=.01, fc=500e6, src_ix=8, src_iy=7,
                      rx_ix_list=[8], rx_iy=7)
    w = create_source(c)
    dc = (c1=nothing, c2=nothing)
    probe = _StripProbe(zeros(c.nx, c.ny), :unset)
    G._forward_traces(c, dc, w, probe, nothing)
    @test probe.layout === :rows
    for count in (1, Val(2), 3)
        probe.layout = :unset
        G._multipole_traces(c, w, probe, nothing, dc, count)
        @test probe.layout === :rows
    end
end

# The layout that a compiled call reaches: a specialization taking `Val{:rows}`
# or `Val{:columns}`, or one of the row kernels, up to `depth` calls down.
function _reached_layouts(ir, depth=3, seen=Set{Any}(), found=Set{Symbol}())
    for s in ir.code
        Meta.isexpr(s, :invoke) || continue
        mi = s.args[1]
        mi isa Core.CodeInstance && (mi = mi.def)
        mi isa Core.MethodInstance || continue
        mi in seen && continue
        push!(seen, mi)
        mi.def.name in (:_magnetic_xrows!, :_electric_xrows!) && push!(found, :rows)
        for T in mi.specTypes.parameters
            T === Val{:rows} && push!(found, :rows)
            T === Val{:columns} && push!(found, :columns)
        end
        depth > 1 && for (code, _) in Base.code_typed_by_type(mi.specTypes)
            _reached_layouts(code, depth - 1, seen, found)
        end
    end
    return found
end

# Under Enzyme the layout resolves to the column blocks: the derivative of
# this product is the factor that the selected layout gives.
_layout_factor(x) = (GPRADFWI._trace_layout() === GPRADFWI._COLUMNS ? 3.0 : 5.0) * x

@testset "Native misfits step by rows; Enzyme differentiates the columns" begin
    G = GPRADFWI
    @test G._trace_layout() === G._ROWS && _layout_factor(1.0) == 5.0
    @test only(only(Enzyme.autodiff(Enzyme.Reverse, _layout_factor, Enzyme.Active, Enzyme.Active(1.0)))) == 3.0
    c = create_config(nx=16, ny=14, nt=5, npml=3, dx=.01, fc=500e6, src_ix=8, src_iy=7,
                      rx_ix_list=[8], rx_iy=7)
    m = fill(4.0, c.nx, c.ny)
    w = create_source(c)
    ir = first(only(Base.code_typed(G._run_forward!, map(typeof, (c, m, m, m, m, w)))))
    @test _reached_layouts(ir) == Set([:rows])
    medium = MultiPoleDebyeMedium(fill(0.5, c.nx, c.ny, 2), cat(fill(2e-10, c.nx, c.ny), fill(2e-9, c.nx, c.ny); dims=3))
    ir = first(only(Base.code_typed(G._run_forward_multipole!, map(typeof, (c, m, medium, m, w)))))
    @test _reached_layouts(ir) == Set([:rows])
    @test G._run_forward!(c, m, m, fill(3e-10, c.nx, c.ny), fill(0.004, c.nx, c.ny), w) ==
          run_forward!(c, m, m, fill(3e-10, c.nx, c.ny), fill(0.004, c.nx, c.ny), w)
end
