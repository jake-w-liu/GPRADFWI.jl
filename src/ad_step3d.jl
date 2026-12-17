# ad_step3d.jl — the native 3D Maxwell–Debye step in the form whose Enzyme reverse
# sweep stores no field values (the design of `ad_step.jl` in 3D).
#
# Only the Ampère coefficients ca, cb and cp of the window, the bounding box of the
# selected voxels, are differentiated, and with pole gradients also the pole
# recurrences c1, c0 and c2 there. Every array that a block never writes is read with
# `_ldc`, each entry once per edge (`_ad3_e_active!`); addresses enter the kernels once
# per block; a row buffer holds the x-shifted neighbours of the x-differences. Each
# window edge writes its old field, its curl term and its old polarizations (with pole
# gradients also its new field) to a record that the caller owns, and its update is
# written in the first-order exact form of `_ad_e_active!`. The fields are those of
# `_yee3_native_step!` bit for bit, up to the sign of a zero field value in the window.

# Zero-based offsets of a cell and of its slot in the CPML memory along axis a, whose
# arrays hold 2p values along a (`_yee3_state`).
@inline _ad3_cell(i, j, k, nx, nxy) = (k - 1) * nxy + (j - 1) * nx + (i - 1)
@inline function _ad3_memory(::Val{a}, i, j, k, off, nx, ny, p2) where {a}
    a == 1 && return (k - 1) * (p2 * ny) + (j - 1) * p2 + (i - off - 1)
    a == 2 && return (k - 1) * (nx * p2) + (j - off - 1) * nx + (i - 1)
    return (k - off - 1) * (nx * ny) + (j - 1) * nx + (i - 1)
end
@inline _ad3_axis(::Val{a}, i, j, k) where {a} = a == 1 ? i : (a == 2 ? j : k)
@inline _ad3_stride(::Val{a}, nx, nxy) where {a} = a == 1 ? 1 : (a == 2 ? nx : nxy)

# The stretched difference of `_yee3_tile_stretch` along axis a; `mM` is the memory or
# `nothing` (no layer along a), with the profile b, c and 1/kappa of the axis.
@inline function _ad3_stretch(mM, pM, mb, pb, mc, pc, mk, pk, ::Val{a}, i, j, k, off, nx, ny, p2, invh,
                              d) where {a}
    isnothing(mM) && return d * invh
    x = _ad3_axis(Val(a), i, j, k) - 1
    m = _ad3_memory(Val(a), i, j, k, off, nx, ny, p2)
    psi = _ldc(mb, pb, x) * _ld(mM, pM, m) + _ldc(mc, pc, x) * d
    _st(mM, pM, m, psi)
    return (_ldc(mk, pk, x) * d + psi) * invh
end

# H[C] over a box. EB = E[B] is differenced along A and EA = E[A] along B (`_yee3_htile!`).
@noinline function _ad3_h!(mH, pH, mEB, pEB, mEA, pEA, mT, pT,
                           mMa, pMa, mba, pba, mca, pca, mka, pka,
                           mMb, pMb, mbb, pbb, mcb, pcb, mkb, pkb,
                           ::Val{C}, nx::Int, ny::Int, nxy::Int, pa2::Int, pb2::Int,
                           i0::Int, i1::Int, j0::Int, j1::Int, k0::Int, k1::Int, offa::Int, offb::Int,
                           invha::Float64, invhb::Float64, dtmu::Float64) where {C}
    A, B = mod1(C + 1, 3), mod1(C + 2, 3)
    sa, sb = _ad3_stride(Val(A), nx, nxy), _ad3_stride(Val(B), nx, nxy)
    len = i1 - i0 + 1
    for k in k0:k1, j in j0:j1
        base = _ad3_cell(i0, j, k, nx, nxy)
        if A == 1
            for n in 0:len-1
                _st(mT, pT, n, _ld(mEB, pEB, base + n + 1))
            end
        elseif B == 1
            for n in 0:len-1
                _st(mT, pT, n, _ld(mEA, pEA, base + n + 1))
            end
        end
        for n in 0:len-1
            c, i = base + n, i0 + n
            da = (A == 1 ? _ld(mT, pT, n) : _ld(mEB, pEB, c + sa)) - _ld(mEB, pEB, c)
            db = (B == 1 ? _ld(mT, pT, n) : _ld(mEA, pEA, c + sb)) - _ld(mEA, pEA, c)
            wa = _ad3_stretch(mMa, pMa, mba, pba, mca, pca, mka, pka, Val(A), i, j, k, offa, nx, ny, pa2, invha, da)
            wb = _ad3_stretch(mMb, pMb, mbb, pbb, mcb, pcb, mkb, pkb, Val(B), i, j, k, offb, nx, ny, pb2, invhb, db)
            _st(mH, pH, c, _ld(mH, pH, c) - dtmu * (wa - wb))
        end
    end
    return nothing
end

# The pole sums of `_yee3_feedback` and `_yee3_relax!` as straight-line code; pole q of
# a 4D array lies `(q-1)*cells` after pole 1.
@generated function _ad3_feedback(new, mcp, pcp, mQ, pQ, c, cells, ::Val{N}) where {N}
    ex = :new
    for q in 1:N
        ex = :($ex + _ldc(mcp, pcp, c + $(q - 1) * cells) * _ld(mQ, pQ, c + $(q - 1) * cells))
    end
    return Expr(:block, Expr(:meta, :inline), ex)
end
@generated function _ad3_relax!(mQ, pQ, m1, p1, m0, p0, m2, p2, old, new, c, cells, ::Val{N}) where {N}
    body = [:(let o = c + $(q - 1) * cells
                  _st(mQ, pQ, o, _ldc(m1, p1, o) * _ld(mQ, pQ, o) + _ldc(m0, p0, o) * old + _ldc(m2, p2, o) * new)
              end) for q in 1:N]
    return Expr(:block, Expr(:meta, :inline), body..., :(return nothing))
end

# E[C] over a box with constant coefficients (`_yee3_etile!`).
@noinline function _ad3_e_fixed!(mE, pE, mQ, pQ, mHB, pHB, mHA, pHA, mT, pT,
                                 mMa, pMa, mba, pba, mca, pca, mka, pka,
                                 mMb, pMb, mbb, pbb, mcb, pcb, mkb, pkb,
                                 mfa, pfa, mfb, pfb, mfp, pfp, m1, p1, m0, p0, m2, p2,
                                 ::Val{C}, np::Val, nx::Int, ny::Int, nxy::Int, cells::Int, pa2::Int, pb2::Int,
                                 i0::Int, i1::Int, j0::Int, j1::Int, k0::Int, k1::Int, offa::Int, offb::Int,
                                 invha::Float64, invhb::Float64) where {C}
    A, B = mod1(C + 1, 3), mod1(C + 2, 3)
    sa, sb = _ad3_stride(Val(A), nx, nxy), _ad3_stride(Val(B), nx, nxy)
    len = i1 - i0 + 1
    for k in k0:k1, j in j0:j1
        base = _ad3_cell(i0, j, k, nx, nxy)
        if A == 1
            for n in 0:len-1
                _st(mT, pT, n, _ld(mHB, pHB, base + n - 1))
            end
        elseif B == 1
            for n in 0:len-1
                _st(mT, pT, n, _ld(mHA, pHA, base + n - 1))
            end
        end
        for n in 0:len-1
            c, i = base + n, i0 + n
            da = _ld(mHB, pHB, c) - (A == 1 ? _ld(mT, pT, n) : _ld(mHB, pHB, c - sa))
            db = _ld(mHA, pHA, c) - (B == 1 ? _ld(mT, pT, n) : _ld(mHA, pHA, c - sb))
            wa = _ad3_stretch(mMa, pMa, mba, pba, mca, pca, mka, pka, Val(A), i, j, k, offa, nx, ny, pa2, invha, da)
            wb = _ad3_stretch(mMb, pMb, mbb, pbb, mcb, pcb, mkb, pkb, Val(B), i, j, k, offb, nx, ny, pb2, invhb, db)
            forcing = wa - wb
            old = _ld(mE, pE, c)
            new = _ad3_feedback(_ldc(mfa, pfa, c) * old + _ldc(mfb, pfb, c) * forcing, mfp, pfp, mQ, pQ, c, cells, np)
            _st(mE, pE, c, new)
            _ad3_relax!(mQ, pQ, m1, p1, m0, p0, m2, p2, old, new, c, cells, np)
        end
    end
    return nothing
end

# The constant pole coefficients fp_1, ..., fp_N of cell c, and the feedback of
# `_ad3_feedback` with them.
@generated function _ad3_pole_values(mfp, pfp, c, cells, ::Val{N}) where {N}
    return Expr(:block, Expr(:meta, :inline), Expr(:tuple, (:(_ldc(mfp, pfp, c + $(q - 1) * cells)) for q in 1:N)...))
end
@generated function _ad3_feedback(new, fp::NTuple{N,Float64}, mQ, pQ, c, cells) where {N}
    ex = :new
    for q in 1:N
        ex = :($ex + fp[$q] * _ld(mQ, pQ, c + $(q - 1) * cells))
    end
    return Expr(:block, Expr(:meta, :inline), ex)
end

# The bracket of the window update: (((ca - fa)*R1 + (cb - fb)*R2) + (cp_1 - fp_1)*RQ_1) + ...
# with the constant coefficients fa, fb and fp as values.
@generated function _ad3_bracket(mca, pca, mcb, pcb, mcp, pcp, fa, fb, fp::NTuple{N,Float64},
                                 mR1, pR1, mR2, pR2, mRQ, pRQ, c, r, cells, rq) where {N}
    ex = :((_ld(mca, pca, c) - fa) * _ldc(mR1, pR1, r) + (_ld(mcb, pcb, c) - fb) * _ldc(mR2, pR2, r))
    for q in 1:N
        o, s = :(c + $(q - 1) * cells), :(r + $(q - 1) * rq)
        ex = :($ex + (_ld(mcp, pcp, $o) - fp[$q]) * _ldc(mRQ, pRQ, $s))
    end
    return Expr(:block, Expr(:meta, :inline), ex)
end

# The recurrence of pole q with differentiated c1, c0 and c2 (constant copies f1, f0, f2):
# (f1*Q + f0*old + f2*new) + (((c1 - f1)*RQ + (c0 - f0)*R1) + (c2 - f2)*RN).
@generated function _ad3_relax_active!(mQ, pQ, m1, p1, m0, p0, m2, p2, mf1, pf1, mf0, pf0, mf2, pf2,
                                       mR1, pR1, mRQ, pRQ, mRN, pRN, old, new, c, r, cells, rq, ::Val{N}) where {N}
    body = [:(let o = c + $(q - 1) * cells, s = r + $(q - 1) * rq
                  f1, f0, f2 = _ldc(mf1, pf1, o), _ldc(mf0, pf0, o), _ldc(mf2, pf2, o)
                  value = f1 * _ld(mQ, pQ, o) + f0 * old + f2 * new
                  value += ((_ld(m1, p1, o) - f1) * _ldc(mRQ, pRQ, s) + (_ld(m0, p0, o) - f0) * _ldc(mR1, pR1, r)) +
                           (_ld(m2, p2, o) - f2) * _ldc(mRN, pRN, r)
                  _st(mQ, pQ, o, value)
              end) for q in 1:N]
    return Expr(:block, Expr(:meta, :inline), body..., :(return nothing))
end

# E[C] of window edges with differentiated coefficients. The first loop of a row writes
# the curl term to W and the old field, curl term and old polarizations to the record
# (R1, R2, RQ at r and r + (q-1)*rq); the second evaluates the update as `_ad_e_active!`.
# With pole gradients (POLES) the second loop keeps the old field in V and writes the
# new one to RN, and a third loop advances the poles with differentiated recurrences.
@noinline function _ad3_e_active!(mE, pE, mQ, pQ, mHB, pHB, mHA, pHA, mT, pT, mW, pW, mV, pV,
                                  mMa, pMa, mba, pba, mca, pca, mka, pka,
                                  mMb, pMb, mbb, pbb, mcb, pcb, mkb, pkb,
                                  mAa, pAa, mAb, pAb, mAp, pAp, m1, p1, m0, p0, m2, p2,
                                  mfa, pfa, mfb, pfb, mfp, pfp, mf1, pf1, mf0, pf0, mf2, pf2,
                                  mR1, pR1, mR2, pR2, mRQ, pRQ, mRN, pRN,
                                  ::Val{C}, np::Val, ::Val{POLES}, nx::Int, ny::Int, nxy::Int, cells::Int,
                                  pa2::Int, pb2::Int, i0::Int, i1::Int, j0::Int, j1::Int, k0::Int, k1::Int,
                                  offa::Int, offb::Int, invha::Float64, invhb::Float64,
                                  rbase::Int, rx::Int, ry::Int, rq::Int) where {C,POLES}
    A, B = mod1(C + 1, 3), mod1(C + 2, 3)
    sa, sb = _ad3_stride(Val(A), nx, nxy), _ad3_stride(Val(B), nx, nxy)
    len = i1 - i0 + 1
    for k in k0:k1, j in j0:j1
        base = _ad3_cell(i0, j, k, nx, nxy)
        r = rbase + ((k - k0) * ry + (j - j0)) * rx
        if A == 1
            for n in 0:len-1
                _st(mT, pT, n, _ld(mHB, pHB, base + n - 1))
            end
        elseif B == 1
            for n in 0:len-1
                _st(mT, pT, n, _ld(mHA, pHA, base + n - 1))
            end
        end
        for n in 0:len-1
            c, i = base + n, i0 + n
            da = _ld(mHB, pHB, c) - (A == 1 ? _ld(mT, pT, n) : _ld(mHB, pHB, c - sa))
            db = _ld(mHA, pHA, c) - (B == 1 ? _ld(mT, pT, n) : _ld(mHA, pHA, c - sb))
            wa = _ad3_stretch(mMa, pMa, mba, pba, mca, pca, mka, pka, Val(A), i, j, k, offa, nx, ny, pa2, invha, da)
            wb = _ad3_stretch(mMb, pMb, mbb, pbb, mcb, pcb, mkb, pkb, Val(B), i, j, k, offb, nx, ny, pb2, invhb, db)
            forcing = wa - wb
            _st(mW, pW, n, forcing)
            _st(mR1, pR1, r + n, _ld(mE, pE, c))
            _st(mR2, pR2, r + n, forcing)
            _ad3_record_poles!(mRQ, pRQ, mQ, pQ, c, r + n, cells, rq, np)
        end
        for n in 0:len-1
            c = base + n
            old = _ld(mE, pE, c)
            # Each constant coefficient is read once: read a second time for the bracket,
            # fa, fb and fp were stored by Enzyme at every window edge and step.
            fa, fb, fp = _ldc(mfa, pfa, c), _ldc(mfb, pfb, c), _ad3_pole_values(mfp, pfp, c, cells, np)
            new = _ad3_feedback(fa * old + fb * _ld(mW, pW, n), fp, mQ, pQ, c, cells)
            new += _ad3_bracket(mAa, pAa, mAb, pAb, mAp, pAp, fa, fb, fp, mR1, pR1, mR2, pR2, mRQ, pRQ, c, r + n,
                                cells, rq)
            _st(mE, pE, c, new)
            if POLES
                _st(mV, pV, n, old)
                _st(mRN, pRN, r + n, new)
            else
                _ad3_relax!(mQ, pQ, m1, p1, m0, p0, m2, p2, old, new, c, cells, np)
            end
        end
        if POLES
            for n in 0:len-1
                c = base + n
                _ad3_relax_active!(mQ, pQ, m1, p1, m0, p0, m2, p2, mf1, pf1, mf0, pf0, mf2, pf2,
                                   mR1, pR1, mRQ, pRQ, mRN, pRN, _ld(mV, pV, n), _ld(mE, pE, c), c, r + n, cells, rq, np)
            end
        end
    end
    return nothing
end

@generated function _ad3_record_poles!(mRQ, pRQ, mQ, pQ, c, r, cells, rq, ::Val{N}) where {N}
    body = [:(_st(mRQ, pRQ, r + $(q - 1) * rq, _ld(mQ, pQ, c + $(q - 1) * cells))) for q in 1:N]
    return Expr(:block, Expr(:meta, :inline), body..., :(return nothing))
end

# ---- sweeps --------------------------------------------------------------------------
# `S` holds the differentiated arrays as (memory, pointer) pairs: the state groups, the
# row buffer T, the curl row W, the old-field row V and the Ampère (and with pole
# gradients pole) coefficients `A`; `K` the constant ones: the coefficient copies `F`,
# the profiles and the record `R`. Each sweep is the nine-tile split of
# `_yee3_hsweep!`/`_yee3_esweep!`, written out because a loop over tiles that mix
# differentiated memories and constant profiles would put both in one aggregate.

@inline function _ad3_h_one!(S, g, ::Val{C}, ra, MA, PA, offa, rb, MB, PB, offb, planes) where {C}
    A, B = mod1(C + 1, 3), mod1(C + 2, 3)
    n, p = g.n, g.p
    r = ntuple(axis -> axis == A ? ra : (axis == B ? rb : 1:n[C]), Val(3))
    r3 = intersect(r[3], planes)
    (isempty(r[1]) || isempty(r[2]) || isempty(r3)) && return nothing
    _ad3_h!(S.H[C]..., S.E[B]..., S.E[A]..., S.T..., MA..., PA..., MB..., PB..., Val(C), n[1], n[2], n[1] * n[2],
            2p[A], 2p[B], first(r[1]), last(r[1]), first(r[2]), last(r[2]), first(r3), last(r3), offa, offb,
            g.invh[A], g.invh[B], g.dtmu)
    return nothing
end

@inline function _ad3_h_sweep!(S, K, g, ::Val{C}, planes) where {C}
    A, B = mod1(C + 1, 3), mod1(C + 2, 3)
    n, p = g.n, g.p
    N = _NO_ARRAY
    MA, MB, PA, PB, NP = S.psiH[2C-1], S.psiH[2C], K.h[A], K.h[B], (N..., N..., N...)
    a1, a2, a3 = 1:p[A], (p[A]+1):(n[A]-p[A]-1), (n[A]-p[A]):(n[A]-1)
    b1, b2, b3 = 1:p[B], (p[B]+1):(n[B]-p[B]-1), (n[B]-p[B]):(n[B]-1)
    oa, ob = n[A] - 2p[A] - 1, n[B] - 2p[B] - 1
    _ad3_h_one!(S, g, Val(C), a1, MA, PA, 0, b1, MB, PB, 0, planes)
    _ad3_h_one!(S, g, Val(C), a2, N, NP, 0, b1, MB, PB, 0, planes)
    _ad3_h_one!(S, g, Val(C), a3, MA, PA, oa, b1, MB, PB, 0, planes)
    _ad3_h_one!(S, g, Val(C), a1, MA, PA, 0, b2, N, NP, 0, planes)
    _ad3_h_one!(S, g, Val(C), a2, N, NP, 0, b2, N, NP, 0, planes)
    _ad3_h_one!(S, g, Val(C), a3, MA, PA, oa, b2, N, NP, 0, planes)
    _ad3_h_one!(S, g, Val(C), a1, MA, PA, 0, b3, MB, PB, ob, planes)
    _ad3_h_one!(S, g, Val(C), a2, N, NP, 0, b3, MB, PB, ob, planes)
    _ad3_h_one!(S, g, Val(C), a3, MA, PA, oa, b3, MB, PB, ob, planes)
    return nothing
end

@inline function _ad3_e_fixed_box!(S, K, g, ::Val{C}, MA, PA, MB, PB, x, y, z, offa, offb) where {C}
    (isempty(x) || isempty(y) || isempty(z)) && return nothing
    A, B = mod1(C + 1, 3), mod1(C + 2, 3)
    n, p = g.n, g.p
    _ad3_e_fixed!(S.E[C]..., S.Q[C]..., S.H[B]..., S.H[A]..., S.T..., MA..., PA..., MB..., PB..., K.F...,
                  Val(C), g.poles, n[1], n[2], n[1] * n[2], n[1] * n[2] * n[3], 2p[A], 2p[B],
                  first(x), last(x), first(y), last(y), first(z), last(z), offa, offb, g.invh[A], g.invh[B])
    return nothing
end

# One electric tile split at the window box w (`nothing`: no window).
@inline function _ad3_e_box!(S, K, g, w, slot, poles::Val, ::Val{C}, MA, PA, MB, PB, r1, r2, r3,
                             offa, offb) where {C}
    if isnothing(w) || last(r1) < w.ilo || first(r1) > w.ihi || last(r2) < w.jlo || first(r2) > w.jhi ||
       last(r3) < w.klo || first(r3) > w.khi
        _ad3_e_fixed_box!(S, K, g, Val(C), MA, PA, MB, PB, r1, r2, r3, offa, offb)
        return nothing
    end
    A, B = mod1(C + 1, 3), mod1(C + 2, 3)
    n, p = g.n, g.p
    kin = max(first(r3), w.klo):min(last(r3), w.khi)
    jin = max(first(r2), w.jlo):min(last(r2), w.jhi)
    iin = max(first(r1), w.ilo):min(last(r1), w.ihi)
    _ad3_e_fixed_box!(S, K, g, Val(C), MA, PA, MB, PB, r1, r2, first(r3):first(kin)-1, offa, offb)
    _ad3_e_fixed_box!(S, K, g, Val(C), MA, PA, MB, PB, r1, first(r2):first(jin)-1, kin, offa, offb)
    _ad3_e_fixed_box!(S, K, g, Val(C), MA, PA, MB, PB, first(r1):first(iin)-1, jin, kin, offa, offb)
    rbase = slot + (C - 1) * w.cells + ((first(kin) - w.klo) * w.ny + (first(jin) - w.jlo)) * w.nx +
            (first(iin) - w.ilo)
    # The pole recurrences: differentiated with pole gradients, constant otherwise.
    AC = poles === Val(true) ? (S.amp..., S.pol...) : (S.amp..., K.pol...)
    _ad3_e_active!(S.E[C]..., S.Q[C]..., S.H[B]..., S.H[A]..., S.T..., S.W..., S.V..., MA..., PA..., MB..., PB...,
                   AC..., K.F..., K.R..., Val(C), g.poles, poles, n[1], n[2], n[1] * n[2], n[1] * n[2] * n[3],
                   2p[A], 2p[B], first(iin), last(iin), first(jin), last(jin), first(kin), last(kin), offa, offb,
                   g.invh[A], g.invh[B], rbase, w.nx, w.ny, K.rq)
    _ad3_e_fixed_box!(S, K, g, Val(C), MA, PA, MB, PB, last(iin)+1:last(r1), jin, kin, offa, offb)
    _ad3_e_fixed_box!(S, K, g, Val(C), MA, PA, MB, PB, r1, last(jin)+1:last(r2), kin, offa, offb)
    _ad3_e_fixed_box!(S, K, g, Val(C), MA, PA, MB, PB, r1, r2, last(kin)+1:last(r3), offa, offb)
    return nothing
end

@inline function _ad3_e_one!(S, K, g, w, slot, poles, ::Val{C}, ra, MA, PA, offa, rb, MB, PB, offb,
                             planes) where {C}
    A, B = mod1(C + 1, 3), mod1(C + 2, 3)
    r = ntuple(axis -> axis == A ? ra : (axis == B ? rb : 1:(g.n[C]-1)), Val(3))
    r3 = intersect(r[3], planes)
    (isempty(r[1]) || isempty(r[2]) || isempty(r3)) && return nothing
    _ad3_e_box!(S, K, g, w, slot, poles, Val(C), MA, PA, MB, PB, r[1], r[2], r3, offa, offb)
    return nothing
end

@inline function _ad3_e_sweep!(S, K, g, w, slot, poles, ::Val{C}, planes) where {C}
    A, B = mod1(C + 1, 3), mod1(C + 2, 3)
    n, p = g.n, g.p
    N = _NO_ARRAY
    MA, MB, PA, PB, NP = S.psiE[2C-1], S.psiE[2C], K.e[A], K.e[B], (N..., N..., N...)
    # The outer tangential electric edges are fixed, so each range starts at 2.
    a1, a2, a3 = 2:p[A], max(2, p[A] + 1):min(n[A] - 1, n[A] - p[A]), (n[A]-p[A]+1):(n[A]-1)
    b1, b2, b3 = 2:p[B], max(2, p[B] + 1):min(n[B] - 1, n[B] - p[B]), (n[B]-p[B]+1):(n[B]-1)
    oa, ob = n[A] - 2p[A], n[B] - 2p[B]
    _ad3_e_one!(S, K, g, w, slot, poles, Val(C), a1, MA, PA, 0, b1, MB, PB, 0, planes)
    _ad3_e_one!(S, K, g, w, slot, poles, Val(C), a2, N, NP, 0, b1, MB, PB, 0, planes)
    _ad3_e_one!(S, K, g, w, slot, poles, Val(C), a3, MA, PA, oa, b1, MB, PB, 0, planes)
    _ad3_e_one!(S, K, g, w, slot, poles, Val(C), a1, MA, PA, 0, b2, N, NP, 0, planes)
    _ad3_e_one!(S, K, g, w, slot, poles, Val(C), a2, N, NP, 0, b2, N, NP, 0, planes)
    _ad3_e_one!(S, K, g, w, slot, poles, Val(C), a3, MA, PA, oa, b2, N, NP, 0, planes)
    _ad3_e_one!(S, K, g, w, slot, poles, Val(C), a1, MA, PA, 0, b3, MB, PB, ob, planes)
    _ad3_e_one!(S, K, g, w, slot, poles, Val(C), a2, N, NP, 0, b3, MB, PB, ob, planes)
    _ad3_e_one!(S, K, g, w, slot, poles, Val(C), a3, MA, PA, oa, b3, MB, PB, ob, planes)
    return nothing
end

# ---- step and block ------------------------------------------------------------------

# The window: the bounding box of the selected anchors, given as the linear indices of
# `_r3_mask_cells`, which checks the mask and copies a device mask to the host.
function _ad3_window(grid::YeeGrid3D, cells::AbstractVector{<:Integer})
    ilo = jlo = klo = typemax(Int)
    ihi = jhi = khi = typemin(Int)
    index = CartesianIndices(size(grid))
    for c in cells
        i, j, k = Tuple(index[c])
        ilo, ihi, jlo, jhi, klo, khi = min(ilo, i), max(ihi, i), min(jlo, j), max(jhi, j), min(klo, k), max(khi, k)
    end
    ilo > ihi && return nothing
    nx, ny = ihi - ilo + 1, jhi - jlo + 1
    return (; ilo, ihi, jlo, jhi, klo, khi, nx, ny, cells=nx * ny * (khi - klo + 1))
end

# Record values per window anchor and step: the old field, the curl term and the old
# polarizations of each of the three edges, with pole gradients also the new field.
_ad3_record_values(npoles, poles::Bool) = 3 * (2 + npoles + poles)
_ad3_record_step_bytes(window, npoles, poles::Bool) =
    isnothing(window) ? 0 : Base.checked_mul(sizeof(Float64) * _ad3_record_values(npoles, poles), window.cells)

_ad3_profile_parts(pr) = map(x -> (_parts(x.b)..., _parts(x.c)..., _parts(x.ik)...), pr)

_ad3_source_active(w, src) = !isnothing(w) && w.ilo <= src[1] <= w.ihi &&
                             w.jlo <= src[2] <= w.jhi && w.klo <= src[3] <= w.khi

# One step: the order of the forward solver's step (`_yee3_fast_step!`), the three
# components one z plane at a time, with the window split. The updates of a phase
# are independent, so the fields equal those of `_yee3_native_step!`; each plane
# of the fields and coefficients is then read while it is in cache, in the
# primal and in Enzyme's reverse pass.
@inline function _ad3_window_step!(S, K, state, amp, pol, fixed, profiles, g, source, amplitude,
                                   source_active, w, slot, poles)
    for k in 1:g.n[3]
        plane = k:k
        _ad3_h_sweep!(S, K, g, Val(1), plane)
        _ad3_h_sweep!(S, K, g, Val(2), plane)
        _ad3_h_sweep!(S, K, g, Val(3), plane)
    end
    held = _yee3_hold_source(state, g, source)
    for k in 1:g.n[3]
        plane = k:k
        _ad3_e_sweep!(S, K, g, w, slot, poles, Val(1), plane)
        _ad3_e_sweep!(S, K, g, w, slot, poles, Val(2), plane)
        _ad3_e_sweep!(S, K, g, w, slot, poles, Val(3), plane)
    end
    if source_active
        _yee3_drive_source!(state, amp, pol, profiles, g, source, amplitude, held)
    else
        _yee3_drive_source!(state, fixed, poles === Val(true) ? fixed.pol : pol,
                            profiles, g, source, amplitude, held)
    end
    return nothing
end

# Zero-based cell offsets and components (1 to 6 for Ex, Ey, Ez, Hx, Hy, Hz) of the
# receiver points of `_yee3_point` on a grid of `dims` cells.
function _ad3_receivers(dims, points, layout=_r3_receiver_layout(points))
    cell = LinearIndices(dims)
    component,groups = layout
    # A survey can mix vector and matrix gathers. The offsets and components
    # must have one concrete layout when Enzyme compiles the first shot.
    return (; offset=vec([cell[p[1], p[2], p[3]] - 1 for p in points]),
              component,groups)
end

# Evaluate the constant and linear coefficients of the collocated
# half-squares at the sampled field, retaining every observation.
function _ad3_group_loss(sample, observations, n, indices, a, b)
    parts = (0.,0.)
    s = c = 0.
    lost = false
    @inbounds for t in a:b
        residual = _r3_residual(sample,observations[n,indices[t]])
        parts = _add_receiver_loss(parts,residual)
        s,c,tail = _receiver_seed_step(s,c,residual)
        lost |= !iszero(tail)
    end
    seed = lost ? _exact_receiver_seed_sum(t->_r3_residual(sample,observations[n,indices[t]]),a:b) : s+c
    return sample,seed,parts
end
EnzymeRules.inactive(::typeof(_ad3_group_loss), args...) = nothing

# Expand about the frozen sample. The displacement vanishes in the primal
# evaluation, but its square supplies one unit of curvature per channel.
@inline function _ad3_group_objective(sample, observations, n, indices, a, b)
    base,seed,parts = _ad3_group_loss(sample,observations,n,indices,a,b)
    d = sample-base
    return parts[1]+d*seed+(b-a+1)*_half_square(d),parts[2]
end

# Component u of the fields at zero-based offset o; E and H hold (memory, pointer) pairs.
# The array is chosen with `ifelse`: with six branches, Enzyme kept about 17 bytes per
# receiver and step instead of 8.
@inline function _ad3_sample(E, H, o, u)
    m = ifelse(u == 1, E[1][1], ifelse(u == 2, E[2][1], ifelse(u == 3, E[3][1],
        ifelse(u == 4, H[1][1], ifelse(u == 5, H[2][1], H[3][1])))))
    p = ifelse(u == 1, E[1][2], ifelse(u == 2, E[2][2], ifelse(u == 3, E[3][2],
        ifelse(u == 4, H[1][2], ifelse(u == 5, H[2][2], H[3][2])))))
    return _ld(m, p, o)
end

# The block objective of `_ad3_block!` for the window step. `amp` (and with pole
# gradients `pol`) are differentiated; `fixed` holds their constant copies.
# `receivers` comes from `_ad3_receivers`. Its offsets and components are read with
# `_ldci` and the samples with `_ld`, as in 2D (`_ad_block_loss!`), so that Enzyme
# keeps one value (8 bytes) per receiver and step and reads the receivers again.
function _ad3_window_block!(state, amp, pol, rows, fixed, profiles, g, source, receivers, current,
                            observations, window, record, poles, lo, hi, loss_parts, seeds,
                            source_activity=Val(_ad3_source_active(window,source)),seed_scale=1.)
    P = poles === Val(true)
    polparts(x) = (_parts(x.c1)..., _parts(x.c0)..., _parts(x.c2)...)
    # Differentiated arrays only in S, constant ones only in K (see the sweeps).
    S = (; E=map(_parts, state.E), H=map(_parts, state.H), Q=map(_parts, state.Q), psiH=map(_parts, state.psiH),
           psiE=map(_parts, state.psiE), T=_parts(rows.buffer), W=_parts(rows.work), V=_parts(rows.old),
           amp=(_parts(amp.ca)..., _parts(amp.cb)..., _parts(amp.cp)...), pol=P ? polparts(pol) : nothing)
    K = (; F=(_parts(fixed.ca)..., _parts(fixed.cb)..., _parts(fixed.cp)..., polparts(P ? fixed.pol : pol)...),
           pol=P ? nothing : polparts(pol),
           e=_ad3_profile_parts(profiles.e), h=_ad3_profile_parts(profiles.h),
           R=(_parts(record.e)..., _parts(record.f)..., _parts(record.q)..., _parts(record.n)...),
           rq=length(record.e))
    w = window
    per = isnothing(w) ? 0 : 3 * w.cells
    source_active = source_activity === Val(true)
    offsets, components = _parts(receivers.offset), _parts(receivers.component)
    groups = receivers.groups
    count = isnothing(groups) ? length(receivers.offset) : length(groups.representatives)
    ordinary = tiny = raw_tiny = 0.0
    @inbounds for n in lo:hi
        _ad3_window_step!(S, K, state, amp, pol, fixed, profiles, g, source, current[n],
                          source_active, w, (n - lo) * per, poles)
        for k in 1:count
            r = isnothing(groups) ? k : groups.representatives[k]
            sample = _ad3_sample(S.E, S.H, _ldci(offsets..., r - 1), _ldci(components..., r - 1))
            if !isnothing(seeds)
                # The unscaled product can overflow for a small shot weight.
                ordinary += sample * (seeds[n, r] * seed_scale)
                continue
            end
            if !isnothing(groups) && groups.starts[k+1] > groups.starts[k]+1
                parts = _ad3_group_objective(sample,observations,n,groups.indices,
                                             groups.starts[k],groups.starts[k+1]-1)
                ordinary += parts[1]
                tiny += parts[2]
                continue
            end
            residual = _r3_residual(sample,observations[n, r])
            half = _half_square(residual)
            if _tiny_residual(residual)
                tiny += _half_square(residual * 0x1p64)
                raw_tiny += half
            else
                ordinary += half
            end
        end
    end
    loss_parts[1], loss_parts[2] = ordinary, tiny
    # Only the reverse seed is scaled. The reported loss uses loss_parts.
    return isnothing(seeds) ? (ordinary + raw_tiny)*seed_scale : ordinary
end
