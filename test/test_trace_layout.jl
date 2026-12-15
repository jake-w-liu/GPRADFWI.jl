using Test, GPRADFWI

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
