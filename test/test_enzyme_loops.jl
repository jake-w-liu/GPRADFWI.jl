using Test, Enzyme, GPRADFWI

@testset "Loop independence applies only outside Enzyme" begin
    # The reverse of a spatial difference adds to both neighbours. A gradient
    # can agree by chance when the compiler does not vectorize a short strip.
    # Check the metadata Enzyme actually receives, even for a direct tile call.
    function check_tile(f, args...)
        ivdep(ir) = any(e -> Meta.isexpr(e, :loopinfo) && Symbol("julia.ivdep") in e.args, ir.code)
        types = map(typeof, args)
        @test ivdep(first(only(Base.code_typed(f, Tuple{types...}))))
        annotated = Tuple{Duplicated{first(types)}, map(t -> Const{t}, Base.tail(types))...}
        ir, rt = only(Enzyme.Compiler.enzyme_code_typed(f, Const, annotated))
        @test rt === Nothing
        @test !ivdep(ir)
    end
    G = GPRADFWI
    r = 2:9
    a, v = ones(12,12), ones(12)
    dc = G.DebyeCoeffs(a,a,a,a,a)
    cp = (; kappa_ex=v, be_x=v, ce_x=v)
    check_tile(G._magnetic_xrows!, a,a,a,v,v,v,1.,r,r,0)
    check_tile(G._electric_xrows!, a,a,a,a,dc,dc,cp,a,nothing,r,r,0,0,1.,1.)
    b, q = ones(12,12,12), ones(12,12,12,1)
    props = (; ca=b, cb=b, cp=q, c1=q, c0=q, c2=q)
    check_tile(G._yee3_htile_simd!, b,b,b,nothing,nothing,nothing,nothing,1.,1.,1.,Val(3),r,r,r,0,0)
    check_tile(G._yee3_etile_simd!, b,q,b,b,nothing,nothing,nothing,nothing,1.,1.,props,props,
               Val(3),Val(1),r,r,r,0,0)
    check_tile(G._r3n_htile!, b,b,b,nothing,nothing,1.,1.,1.,1.,Val(3),r,r,r)
    check_tile(G._adj_hx_row!, (; aHx=a, W=a), (; idy=1.), (; nx=12), 3, 1, nothing)
end
