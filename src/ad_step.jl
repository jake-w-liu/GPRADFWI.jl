# ad_step.jl — the 2D time step (one or several Debye poles) in the form whose Enzyme
# reverse sweep stores no field values and runs at a few forward steps per step.
#
# Enzyme's reverse sweep needs some values of the forward sweep. It reloads a value from
# memory when it can prove that the memory still holds it, and otherwise stores it during
# the forward sweep. On the time step of `fdtd.jl` the rule stores, at every step, the
# coefficients of every cell although no step writes them: the coefficients reach the
# loops through Julia arrays, and Enzyme cannot prove that these arrays differ from the
# fields that the step writes. This file writes the same step so that the reverse sweep
# stores nothing but one value per receiver and step, for the derivative of the misfit,
# and a few values per step (Enzyme 0.13.221 on Julia 1.13; `test_ad_step.jl` checks it
# through the allocations of a gradient):
#
# 1. Arrays that a block of steps never writes (the coefficients, the CPML profiles and
#    the record of item 2) are read with `_ldc`. Its load carries Enzyme's mark
#    `enzyme_nocache`, so the reverse sweep reads the array again. The load is formed as
#    Julia forms an array load (`julia.gc_loaded` on the array's memory, address space
#    13), so that LLVM still vectorizes loops that mix it with ordinary array loads.
# 2. Only the coefficients of the window, the bounding box of the inverted cells, are
#    differentiated. Each window cell writes the values that the derivative of its update
#    needs (old field, curl, the old polarization of each pole and, with pole gradients,
#    the new field) to a record that the caller owns (`_ad_e_active!`).
# 3. Every array enters the loops as its memory object and data pointer, taken once per
#    block of steps, so that the reverse sweep finds the addresses as values. Taken in a
#    loop over rows, they would be stored once per row.
# 4. The reverse of a difference along a loop (Hy[i] - Hy[i-1]) adds to two neighbouring
#    entries of one array in one iteration, which LLVM does not vectorize. The step first
#    copies the shifted row to a buffer, so that each reverse iteration adds to one entry
#    per array.
# 5. The stretching coefficients of a y-strip row are arguments of one kernel call per
#    row: read inside a kernel's outer loop, they would be read again in every cell of the
#    reverse sweep.
#
# The fields are those of `_wave_step!` and `_multipole_step!` value for value: every
# expression of the production step is evaluated in the same order.

# ---- memory access -------------------------------------------------------------------
# Offsets are zero-based and in elements. `m` is the memory object of an array and `d` a
# pointer into it; the caller keeps the array alive.

# `llvmcall` needs the IR as a literal, so the functions are generated. The
# declaration of `julia.gc_loaded` carries Julia's attributes: without them the call
# stays inside the loops.
const _ad_llvm_index = "i$(8sizeof(Int))"

for (name, mark) in ((:_ld, ""), (:_ldc, ", !enzyme_nocache !0"))
    ir = """
        declare noundef nonnull ptr addrspace(13) @julia.gc_loaded(ptr addrspace(10) nocapture noundef nonnull readnone, ptr noundef nonnull readnone) #1
        define double @entry(ptr addrspace(10) %m, ptr %d, $_ad_llvm_index %k) #0 {
        top:
          %b = call ptr addrspace(13) @julia.gc_loaded(ptr addrspace(10) %m, ptr %d)
          %q = getelementptr inbounds double, ptr addrspace(13) %b, $_ad_llvm_index %k
          %v = load double, ptr addrspace(13) %q, align $(Base.datatype_alignment(Float64))$(mark)
          ret double %v
        }
        attributes #0 = { alwaysinline }
        attributes #1 = { norecurse nosync nounwind speculatable willreturn memory(none) }
        !0 = !{}
        """
    @eval @inline $name(m::Memory{Float64}, d::Ptr{Float64}, k::Int) =
        Base.llvmcall(($ir, "entry"), Float64, Tuple{Memory{Float64},Ptr{Float64},Int}, m, d, k)
end
# `_ldc` is the load of an array that the differentiated code does not write.

let ir = """
        declare noundef nonnull ptr addrspace(13) @julia.gc_loaded(ptr addrspace(10) nocapture noundef nonnull readnone, ptr noundef nonnull readnone) #1
        define void @entry(ptr addrspace(10) %m, ptr %d, $_ad_llvm_index %k, double %v) #0 {
        top:
          %b = call ptr addrspace(13) @julia.gc_loaded(ptr addrspace(10) %m, ptr %d)
          %q = getelementptr inbounds double, ptr addrspace(13) %b, $_ad_llvm_index %k
          store double %v, ptr addrspace(13) %q, align $(Base.datatype_alignment(Float64))
          ret void
        }
        attributes #0 = { alwaysinline }
        attributes #1 = { norecurse nosync nounwind speculatable willreturn memory(none) }
        """
    @eval @inline function _st(m::Memory{Float64}, d::Ptr{Float64}, k::Int, v::Float64)
        Base.llvmcall(($ir, "entry"), Cvoid, Tuple{Memory{Float64},Ptr{Float64},Int,Float64}, m, d, k, v)
        return nothing
    end
end

# A marked load of an integer array (receiver offsets).
let ir = """
        declare noundef nonnull ptr addrspace(13) @julia.gc_loaded(ptr addrspace(10) nocapture noundef nonnull readnone, ptr noundef nonnull readnone) #1
        define $_ad_llvm_index @entry(ptr addrspace(10) %m, ptr %d, $_ad_llvm_index %k) #0 {
        top:
          %b = call ptr addrspace(13) @julia.gc_loaded(ptr addrspace(10) %m, ptr %d)
          %q = getelementptr inbounds $_ad_llvm_index, ptr addrspace(13) %b, $_ad_llvm_index %k
          %v = load $_ad_llvm_index, ptr addrspace(13) %q, align $(Base.datatype_alignment(Int)), !enzyme_nocache !0
          ret $_ad_llvm_index %v
        }
        attributes #0 = { alwaysinline }
        attributes #1 = { norecurse nosync nounwind speculatable willreturn memory(none) }
        !0 = !{}
        """
    @eval @inline _ldci(m::Memory{Int}, d::Ptr{Int}, k::Int) =
        Base.llvmcall(($ir, "entry"), Int, Tuple{Memory{Int},Ptr{Int},Int}, m, d, k)
end

# Memory object and data pointer of an array; `nothing` stands for an absent array.
@inline _parts(a::Array{Float64}) = (a.ref.mem, pointer(a))
@inline _parts(a::Array{Int}) = (a.ref.mem, pointer(a))
@inline _parts(::Nothing) = (nothing, nothing)
const _NO_ARRAY = (nothing, nothing)

# ---- magnetic kernels ----------------------------------------------------------------

# Hx in the rows j0:j1, all columns. `mM` is the y-memory of these rows (rows j-joff) or
# `nothing`; bk, ck and sk are the stretching coefficients of a strip row, passed one row
# at a time (item 5). The difference is across rows: its reverse adds to two rows.
@noinline function _ad_hx!(mH, pH, mE, pE, mM, pM, nx::Int, j0::Int, j1::Int, joff::Int,
                           scale::Float64, bk::Float64, ck::Float64, sk::Float64)
    for j in j0:j1
        k = (j - 1) * nx
        kM = (j - joff - 1) * nx
        for n in 0:nx-1
            delta = _ld(mE, pE, k + nx + n) - _ld(mE, pE, k + n)
            if isnothing(mM)
                _st(mH, pH, k + n, _ld(mH, pH, k + n) + scale * delta)
            else
                h = _ld(mH, pH, k + n) + sk * delta
                value = bk * _ld(mM, pM, kM + n) + ck * delta
                _st(mM, pM, kM + n, value)
                _st(mH, pH, k + n, h + scale * value)
            end
        end
    end
    return nothing
end

# Hy in the columns i0:i1 of the rows j0:j1. `mM` is the x-memory of these columns
# (columns i-ioff, `p` rows per grid row) or `nothing`, with the profile vectors b, c and
# s (= scale/kappa) of the columns. The right neighbours are first copied to the row
# buffer T (item 4).
@noinline function _ad_hy!(mH, pH, mE, pE, mT, pT, mM, pM, mb, pb, mc, pc, ms, ps,
                           nx::Int, p::Int, i0::Int, i1::Int, j0::Int, j1::Int, ioff::Int,
                           scale::Float64)
    len = i1 - i0 + 1
    for j in j0:j1
        k = (j - 1) * nx + i0 - 1
        kM = (j - 1) * p + i0 - ioff - 1
        for n in 0:len-1
            _st(mT, pT, n, _ld(mE, pE, k + n + 1))
        end
        for n in 0:len-1
            delta = _ld(mT, pT, n) - _ld(mE, pE, k + n)
            if isnothing(mM)
                _st(mH, pH, k + n, _ld(mH, pH, k + n) + scale * delta)
            else
                h = _ld(mH, pH, k + n) + _ldc(ms, ps, i0 - 1 + n) * delta
                value = _ldc(mb, pb, i0 - 1 + n) * _ld(mM, pM, kM + n) + _ldc(mc, pc, i0 - 1 + n) * delta
                _st(mM, pM, kM + n, value)
                _st(mH, pH, k + n, h + scale * value)
            end
        end
    end
    return nothing
end

# ---- electric kernels ----------------------------------------------------------------
# Both kernels advance Ez, Pz and the electric CPML memories of the columns i0:i1 in the
# rows j0:j1. `mX` is the x-memory (columns i-xoff, `p` rows per grid row) with the
# profiles rk = 1/(kappa*dx), b and c of the columns, or `nothing`; `mY` is the y-memory
# (rows j-yoff) or `nothing`, with the row's ry = 1/(kappa*dy), bey and cey.

# Coefficients that are not differentiated.
@noinline function _ad_e_fixed!(mE, pE, mP, pP, mHy, pHy, mHx, pHx, mT, pT,
                                mca, pca, mcb, pcb, mcp, pcp, mc1, pc1, mc2, pc2,
                                mX, pX, mrk, prk, mbx, pbx, mcx, pcx, mY, pY,
                                nx::Int, p::Int, i0::Int, i1::Int, j0::Int, j1::Int,
                                xoff::Int, yoff::Int, rdx::Float64, rdy::Float64,
                                ry::Float64, bey::Float64, cey::Float64)
    len = i1 - i0 + 1
    for j in j0:j1
        k = (j - 1) * nx + i0 - 1
        kX = (j - 1) * p + i0 - xoff - 1
        kY = (j - yoff - 1) * nx + i0 - 1
        for n in 0:len-1
            _st(mT, pT, n, _ld(mHy, pHy, k + n - 1))
        end
        for n in 0:len-1
            c = k + n
            dHy = _ld(mHy, pHy, c) - _ld(mT, pT, n)
            dHx = _ld(mHx, pHx, c) - _ld(mHx, pHx, c - nx)
            rx = isnothing(mX) ? rdx : _ldc(mrk, prk, i0 - 1 + n)
            curl = dHy * rx - dHx * ry
            correction = 0.0
            if !isnothing(mX)
                value = _ldc(mbx, pbx, i0 - 1 + n) * _ld(mX, pX, kX + n) + _ldc(mcx, pcx, i0 - 1 + n) * dHy
                _st(mX, pX, kX + n, value)
                correction += value * rdx
            end
            if !isnothing(mY)
                value = bey * _ld(mY, pY, kY + n) + cey * dHx
                _st(mY, pY, kY + n, value)
                correction -= value * rdy
            end
            pold = _ld(mP, pP, c)
            enew = _ldc(mca, pca, c) * _ld(mE, pE, c) + _ldc(mcb, pcb, c) * (curl + correction) +
                   _ldc(mcp, pcp, c) * pold
            _st(mE, pE, c, enew)
            _st(mP, pP, c, _ldc(mc1, pc1, c) * pold + _ldc(mc2, pc2, c) * enew)
        end
    end
    return nothing
end

# Differentiated coefficients ca, cb and cp, with their constant copies fa, fb and fp.
# The first loop of a row writes the curl q (CPML terms included) to the row array W and
# eold, q and pold to the record R1, R2 and R3 at r = rbase + (j-j0)*rstride + n. The
# second loop evaluates
#     enew = fa*eold + fb*q + fp*pold + ((ca - fa)*R1 + (cb - fb)*R2) + (cp - fp)*R3.
# The bracket is zero because ca == fa bit for bit. Subtracting (0 - bracket)
# adds its derivative while preserving even a negative zero of the production value.
# Its derivative is that of ca*eold + cb*q + cp*pold at this point:
# with respect to ca it is R1 = eold, read again from the record in the reverse sweep, and
# with respect to eold it is fa. Enzyme therefore stores nothing for the window, and the
# record needs no shadow: the derivative of q reaches the curl through W, which the next
# row overwrites only after the reverse sweep has used it.
@noinline function _ad_e_active!(mE, pE, mP, pP, mHy, pHy, mHx, pHx, mT, pT, mW, pW,
                                 mca, pca, mcb, pcb, mcp, pcp, mfa, pfa, mfb, pfb, mfp, pfp,
                                 mc1, pc1, mc2, pc2,
                                 mX, pX, mrk, prk, mbx, pbx, mcx, pcx, mY, pY,
                                 mR1, pR1, mR2, pR2, mR3, pR3,
                                 nx::Int, p::Int, i0::Int, i1::Int, j0::Int, j1::Int,
                                 xoff::Int, yoff::Int, rdx::Float64, rdy::Float64,
                                 ry::Float64, bey::Float64, cey::Float64, rbase::Int, rstride::Int)
    len = i1 - i0 + 1
    for j in j0:j1
        k = (j - 1) * nx + i0 - 1
        kX = (j - 1) * p + i0 - xoff - 1
        kY = (j - yoff - 1) * nx + i0 - 1
        r = rbase + (j - j0) * rstride
        for n in 0:len-1
            _st(mT, pT, n, _ld(mHy, pHy, k + n - 1))
        end
        for n in 0:len-1
            c = k + n
            dHy = _ld(mHy, pHy, c) - _ld(mT, pT, n)
            dHx = _ld(mHx, pHx, c) - _ld(mHx, pHx, c - nx)
            rx = isnothing(mX) ? rdx : _ldc(mrk, prk, i0 - 1 + n)
            curl = dHy * rx - dHx * ry
            correction = 0.0
            if !isnothing(mX)
                value = _ldc(mbx, pbx, i0 - 1 + n) * _ld(mX, pX, kX + n) + _ldc(mcx, pcx, i0 - 1 + n) * dHy
                _st(mX, pX, kX + n, value)
                correction += value * rdx
            end
            if !isnothing(mY)
                value = bey * _ld(mY, pY, kY + n) + cey * dHx
                _st(mY, pY, kY + n, value)
                correction -= value * rdy
            end
            q = curl + correction
            _st(mW, pW, n, q)
            _st(mR1, pR1, r + n, _ld(mE, pE, c))
            _st(mR2, pR2, r + n, q)
            _st(mR3, pR3, r + n, _ld(mP, pP, c))
        end
        for n in 0:len-1
            c = k + n
            eold, pold, q = _ld(mE, pE, c), _ld(mP, pP, c), _ld(mW, pW, n)
            fa, fb, fp = _ldc(mfa, pfa, c), _ldc(mfb, pfb, c), _ldc(mfp, pfp, c)
            enew = fa * eold + fb * q + fp * pold
            bracket = ((_ld(mca, pca, c) - fa) * _ldc(mR1, pR1, r + n) +
                     (_ld(mcb, pcb, c) - fb) * _ldc(mR2, pR2, r + n)) +
                    (_ld(mcp, pcp, c) - fp) * _ldc(mR3, pR3, r + n)
            enew -= 0.0 - bracket
            _st(mE, pE, c, enew)
            _st(mP, pP, c, _ldc(mc1, pc1, c) * pold + _ldc(mc2, pc2, c) * enew)
        end
    end
    return nothing
end

# ---- pole gradients and several poles -----------------------------------------------
# `debye_gradient` also differentiates the pole recurrence c1, c2 (kind :poles), and the
# multipole step advances N polarizations, pole q of an array lying (q-1)*cells after
# pole 1 (kind Val(N)); both keep the arithmetic of their production steps.

# Single pole with differentiated c1 and c2: `_ad_e_active!` with the new field written
# to the record RN, and the polarization advanced in a third loop in the same form,
#     P = (f1*pold + f2*enew) + ((c1 - f1)*R3 + (c2 - f2)*RN).
@noinline function _ad_e_active_pg!(mE, pE, mP, pP, mHy, pHy, mHx, pHx, mT, pT, mW, pW,
                                    mca, pca, mcb, pcb, mcp, pcp, mc1, pc1, mc2, pc2,
                                    mfa, pfa, mfb, pfb, mfp, pfp, mf1, pf1, mf2, pf2,
                                    mX, pX, mrk, prk, mbx, pbx, mcx, pcx, mY, pY,
                                    mR1, pR1, mR2, pR2, mR3, pR3, mRN, pRN,
                                    nx::Int, p::Int, i0::Int, i1::Int, j0::Int, j1::Int,
                                    xoff::Int, yoff::Int, rdx::Float64, rdy::Float64,
                                    ry::Float64, bey::Float64, cey::Float64, rbase::Int, rstride::Int)
    len = i1 - i0 + 1
    for j in j0:j1
        k = (j - 1) * nx + i0 - 1
        kX = (j - 1) * p + i0 - xoff - 1
        kY = (j - yoff - 1) * nx + i0 - 1
        r = rbase + (j - j0) * rstride
        for n in 0:len-1
            _st(mT, pT, n, _ld(mHy, pHy, k + n - 1))
        end
        for n in 0:len-1
            c = k + n
            dHy = _ld(mHy, pHy, c) - _ld(mT, pT, n)
            dHx = _ld(mHx, pHx, c) - _ld(mHx, pHx, c - nx)
            rx = isnothing(mX) ? rdx : _ldc(mrk, prk, i0 - 1 + n)
            curl = dHy * rx - dHx * ry
            correction = 0.0
            if !isnothing(mX)
                value = _ldc(mbx, pbx, i0 - 1 + n) * _ld(mX, pX, kX + n) + _ldc(mcx, pcx, i0 - 1 + n) * dHy
                _st(mX, pX, kX + n, value)
                correction += value * rdx
            end
            if !isnothing(mY)
                value = bey * _ld(mY, pY, kY + n) + cey * dHx
                _st(mY, pY, kY + n, value)
                correction -= value * rdy
            end
            q = curl + correction
            _st(mW, pW, n, q)
            _st(mR1, pR1, r + n, _ld(mE, pE, c))
            _st(mR2, pR2, r + n, q)
            _st(mR3, pR3, r + n, _ld(mP, pP, c))
        end
        for n in 0:len-1
            c = k + n
            eold, pold, q = _ld(mE, pE, c), _ld(mP, pP, c), _ld(mW, pW, n)
            fa, fb, fp = _ldc(mfa, pfa, c), _ldc(mfb, pfb, c), _ldc(mfp, pfp, c)
            enew = fa * eold + fb * q + fp * pold
            bracket = ((_ld(mca, pca, c) - fa) * _ldc(mR1, pR1, r + n) +
                     (_ld(mcb, pcb, c) - fb) * _ldc(mR2, pR2, r + n)) +
                    (_ld(mcp, pcp, c) - fp) * _ldc(mR3, pR3, r + n)
            enew -= 0.0 - bracket
            _st(mE, pE, c, enew)
            _st(mRN, pRN, r + n, enew)
        end
        for n in 0:len-1
            c = k + n
            f1, f2 = _ldc(mf1, pf1, c), _ldc(mf2, pf2, c)
            value = f1 * _ld(mP, pP, c) + f2 * _ld(mE, pE, c)
            bracket = (_ld(mc1, pc1, c) - f1) * _ldc(mR3, pR3, r + n) + (_ld(mc2, pc2, c) - f2) * _ldc(mRN, pRN, r + n)
            value -= 0.0 - bracket
            _st(mP, pP, c, value)
        end
    end
    return nothing
end

# The pole sums of the multipole `_debye_cell!`: feedback 0.0 + cp_1*P_1 + ..., and the
# recurrences P_q = c1_q*P_q + c2_q*enew.
@generated function _ad_feedback(mcp, pcp, mP, pP, c, cells, ::Val{N}) where {N}
    ex = :(0.0)
    for q in 1:N
        ex = :($ex + _ldc(mcp, pcp, c + $(q - 1) * cells) * _ld(mP, pP, c + $(q - 1) * cells))
    end
    return Expr(:block, Expr(:meta, :inline), ex)
end
@generated function _ad_relax!(mP, pP, mc1, pc1, mc2, pc2, enew, c, cells, ::Val{N}) where {N}
    body = [:(let o = c + $(q - 1) * cells
                  _st(mP, pP, o, _ldc(mc1, pc1, o) * _ld(mP, pP, o) + _ldc(mc2, pc2, o) * enew)
              end) for q in 1:N]
    return Expr(:block, Expr(:meta, :inline), body..., :(return nothing))
end
@generated function _ad_record_poles!(mRQ, pRQ, mP, pP, c, r, cells, rq, ::Val{N}) where {N}
    body = [:(_st(mRQ, pRQ, r + $(q - 1) * rq, _ld(mP, pP, c + $(q - 1) * cells))) for q in 1:N]
    return Expr(:block, Expr(:meta, :inline), body..., :(return nothing))
end
@generated function _ad_pole_bracket(mcp, pcp, mfp, pfp, mRQ, pRQ, c, r, cells, rq, ::Val{N}) where {N}
    ex = :(0.0)
    for q in 1:N
        o, s = :(c + $(q - 1) * cells), :(r + $(q - 1) * rq)
        ex = q == 1 ? :((_ld(mcp, pcp, $o) - _ldc(mfp, pfp, $o)) * _ldc(mRQ, pRQ, $s)) :
                      :($ex + (_ld(mcp, pcp, $o) - _ldc(mfp, pfp, $o)) * _ldc(mRQ, pRQ, $s))
    end
    return Expr(:block, Expr(:meta, :inline), ex)
end

# Several poles, constant coefficients (the multipole `_update_E_debye!`).
@noinline function _ad_e_fixed_mp!(mE, pE, mP, pP, mHy, pHy, mHx, pHx, mT, pT,
                                   mca, pca, mcb, pcb, mcp, pcp, mc1, pc1, mc2, pc2,
                                   mX, pX, mrk, prk, mbx, pbx, mcx, pcx, mY, pY,
                                   nx::Int, p::Int, i0::Int, i1::Int, j0::Int, j1::Int,
                                   xoff::Int, yoff::Int, rdx::Float64, rdy::Float64,
                                   ry::Float64, bey::Float64, cey::Float64, np::Val, cells::Int)
    len = i1 - i0 + 1
    for j in j0:j1
        k = (j - 1) * nx + i0 - 1
        kX = (j - 1) * p + i0 - xoff - 1
        kY = (j - yoff - 1) * nx + i0 - 1
        for n in 0:len-1
            _st(mT, pT, n, _ld(mHy, pHy, k + n - 1))
        end
        for n in 0:len-1
            c = k + n
            dHy = _ld(mHy, pHy, c) - _ld(mT, pT, n)
            dHx = _ld(mHx, pHx, c) - _ld(mHx, pHx, c - nx)
            rx = isnothing(mX) ? rdx : _ldc(mrk, prk, i0 - 1 + n)
            curl = dHy * rx - dHx * ry
            correction = 0.0
            if !isnothing(mX)
                value = _ldc(mbx, pbx, i0 - 1 + n) * _ld(mX, pX, kX + n) + _ldc(mcx, pcx, i0 - 1 + n) * dHy
                _st(mX, pX, kX + n, value)
                correction += value * rdx
            end
            if !isnothing(mY)
                value = bey * _ld(mY, pY, kY + n) + cey * dHx
                _st(mY, pY, kY + n, value)
                correction -= value * rdy
            end
            feedback = _ad_feedback(mcp, pcp, mP, pP, c, cells, np)
            enew = _ldc(mca, pca, c) * _ld(mE, pE, c) + _ldc(mcb, pcb, c) * (curl + correction) + feedback
            _st(mE, pE, c, enew)
            _ad_relax!(mP, pP, mc1, pc1, mc2, pc2, enew, c, cells, np)
        end
    end
    return nothing
end

# Several poles, Ampère coefficients ca, cb and cp_q differentiated: the old field, the
# curl term and the N old polarizations are recorded (R1, R2 and RQ at r + (q-1)*rq), and
#     enew = (fa*eold + fb*q + feedback) + (((ca - fa)*R1 + (cb - fb)*R2) + sum_q (cp_q - fp_q)*RQ_q).
@noinline function _ad_e_active_mp!(mE, pE, mP, pP, mHy, pHy, mHx, pHx, mT, pT, mW, pW,
                                    mca, pca, mcb, pcb, mcp, pcp, mfa, pfa, mfb, pfb, mfp, pfp,
                                    mc1, pc1, mc2, pc2,
                                    mX, pX, mrk, prk, mbx, pbx, mcx, pcx, mY, pY,
                                    mR1, pR1, mR2, pR2, mRQ, pRQ,
                                    nx::Int, p::Int, i0::Int, i1::Int, j0::Int, j1::Int,
                                    xoff::Int, yoff::Int, rdx::Float64, rdy::Float64,
                                    ry::Float64, bey::Float64, cey::Float64, rbase::Int, rstride::Int,
                                    np::Val, cells::Int, rq::Int)
    len = i1 - i0 + 1
    for j in j0:j1
        k = (j - 1) * nx + i0 - 1
        kX = (j - 1) * p + i0 - xoff - 1
        kY = (j - yoff - 1) * nx + i0 - 1
        r = rbase + (j - j0) * rstride
        for n in 0:len-1
            _st(mT, pT, n, _ld(mHy, pHy, k + n - 1))
        end
        for n in 0:len-1
            c = k + n
            dHy = _ld(mHy, pHy, c) - _ld(mT, pT, n)
            dHx = _ld(mHx, pHx, c) - _ld(mHx, pHx, c - nx)
            rx = isnothing(mX) ? rdx : _ldc(mrk, prk, i0 - 1 + n)
            curl = dHy * rx - dHx * ry
            correction = 0.0
            if !isnothing(mX)
                value = _ldc(mbx, pbx, i0 - 1 + n) * _ld(mX, pX, kX + n) + _ldc(mcx, pcx, i0 - 1 + n) * dHy
                _st(mX, pX, kX + n, value)
                correction += value * rdx
            end
            if !isnothing(mY)
                value = bey * _ld(mY, pY, kY + n) + cey * dHx
                _st(mY, pY, kY + n, value)
                correction -= value * rdy
            end
            q = curl + correction
            _st(mW, pW, n, q)
            _st(mR1, pR1, r + n, _ld(mE, pE, c))
            _st(mR2, pR2, r + n, q)
            _ad_record_poles!(mRQ, pRQ, mP, pP, c, r + n, cells, rq, np)
        end
        for n in 0:len-1
            c = k + n
            fa, fb = _ldc(mfa, pfa, c), _ldc(mfb, pfb, c)
            enew = fa * _ld(mE, pE, c) + fb * _ld(mW, pW, n) + _ad_feedback(mfp, pfp, mP, pP, c, cells, np)
            bracket = ((_ld(mca, pca, c) - fa) * _ldc(mR1, pR1, r + n) + (_ld(mcb, pcb, c) - fb) * _ldc(mR2, pR2, r + n)) +
                    _ad_pole_bracket(mcp, pcp, mfp, pfp, mRQ, pRQ, c, r + n, cells, rq, np)
            enew -= 0.0 - bracket
            _st(mE, pE, c, enew)
            _ad_relax!(mP, pP, mc1, pc1, mc2, pc2, enew, c, cells, np)
        end
    end
    return nothing
end

# ---- drivers ---------------------------------------------------------------------------

# The constant arrays of the step: CPML profiles, with 1/(kappa*d) for the electric and
# scale/kappa for the magnetic update evaluated as `fdtd.jl` evaluates them.
function _ad_profiles(config::FDTDConfig, cp)
    ax = config.dt / (mu0 * config.dx)
    ay = config.dt / (mu0 * config.dy)
    return (; cp.be_x, cp.ce_x, cp.be_y, cp.ce_y, cp.bh_x, cp.ch_x, cp.bh_y, cp.ch_y,
              rkex=[inv(k * config.dx) for k in cp.kappa_ex], rkey=[inv(k * config.dy) for k in cp.kappa_ey],
              skx=[ax / k for k in cp.kappa_hx], sky=[(-ay) / k for k in cp.kappa_hy])
end

# The window: the bounding box of the selected cells within the electric update region
# 2:nx-1 x 2:ny-1, or `nothing`. Cells outside that region never change, so their
# coefficients have no derivative.
function _ad_window(config::FDTDConfig, mask::AbstractMatrix{Bool})
    ilo, ihi, jlo, jhi = typemax(Int), typemin(Int), typemax(Int), typemin(Int)
    @inbounds for j in 2:config.ny-1, i in 2:config.nx-1
        if mask[i, j]
            ilo, ihi = min(ilo, i), max(ihi, i)
            jlo, jhi = min(jlo, j), max(jhi, j)
        end
    end
    ilo > ihi && return nothing
    len = ihi - ilo + 1
    # Enzyme must know before compiling the sweep whether the source reads
    # differentiated coefficients or their constant copies.
    source_active = Val(ilo <= config.source.ix <= ihi && jlo <= config.source.iy <= jhi)
    return (; ilo, ihi, jlo, jhi, len, cells=len * (jhi - jlo + 1), source_active)
end

_ad_window_cells(window) = isnothing(window) ? 0 : window.cells

# Every array of a block as its memory and data pointer, taken once per block (item 3):
# `A` holds the differentiated arrays and `C` the constant ones. Enzyme needs the two
# apart: an aggregate passed between functions that held both would carry constant
# memory in a shadow.
function _ad_arrays(state, material, rows)
    return (; Ez=_parts(state.Ez), Hx=_parts(state.Hx), Hy=_parts(state.Hy), Pz=_parts(state.Pz),
              ezx1=_parts(state.psi_ezx_x1), ezx2=_parts(state.psi_ezx_x2),
              hyx1=_parts(state.psi_hyx_x1), hyx2=_parts(state.psi_hyx_x2),
              ezy1=_parts(state.psi_ezy_y1), ezy2=_parts(state.psi_ezy_y2),
              hxy1=_parts(state.psi_hxy_y1), hxy2=_parts(state.psi_hxy_y2),
              T=_parts(rows.buffer), W=_parts(rows.work),
              ca=_parts(material.ca), cb=_parts(material.cb), cp=_parts(material.cp),
              # With pole gradients c1 and c2 are differentiated too (kind :poles).
              c1=haskey(material, :c1) ? _parts(material.c1) : _NO_ARRAY,
              c2=haskey(material, :c2) ? _parts(material.c2) : _NO_ARRAY)
end

# Without a constant `polarization` (kind :poles), c1 and c2 are the copies in `fixed`.
function _ad_constants(fixed, polarization, prof, record)
    pc = isnothing(polarization) ? fixed : polarization
    return (; fa=_parts(fixed.ca), fb=_parts(fixed.cb), fp=_parts(fixed.cp),
              c1=_parts(pc.c1), c2=_parts(pc.c2),
              be_x=_parts(prof.be_x), ce_x=_parts(prof.ce_x), be_y=_parts(prof.be_y), ce_y=_parts(prof.ce_y),
              bh_x=_parts(prof.bh_x), ch_x=_parts(prof.ch_x), bh_y=_parts(prof.bh_y), ch_y=_parts(prof.ch_y),
              rkex=_parts(prof.rkex), rkey=_parts(prof.rkey), skx=_parts(prof.skx), sky=_parts(prof.sky),
              R1=_parts(record.e), R2=_parts(record.q), R3=_parts(record.p),
              RN=haskey(record, :n) ? _parts(record.n) : _NO_ARRAY,
              rq=length(record.e))
end

# `kind` is Val(:single), Val(:poles) (single pole, c1 and c2 differentiated) or Val(N)
# (N poles); pole q of a multipole array lies `cells` after pole q-1.
function _ad_geometry(config::FDTDConfig, state, kind, window)
    nx = config.nx
    ix, iy = config.source.ix, config.source.iy
    source_active = !isnothing(window) && window.source_active === Val(true)
    return (; nx, ny=config.ny, kind, cells=nx * config.ny,
              pe=size(state.psi_ezx_x1, 1), ph=size(state.psi_hxy_y1, 2),
              rdx=inv(config.dx), rdy=inv(config.dy), ax=config.dt / (mu0 * config.dx),
              ay=config.dt / (mu0 * config.dy), spacing=(config.dx, config.dy),
              source=(iy - 1) * nx + ix - 1, source_active)
end

@inline function _ad_update_H!(A, C, g)
    nx, ny, p, ax, ay = g.nx, g.ny, g.ph, g.ax, g.ay
    N = _NO_ARRAY
    if p == 0
        _ad_hx!(A.Hx..., A.Ez..., N..., nx, 1, ny - 1, 0, -ay, 0.0, 0.0, 0.0)
    else
        for j in 1:p
            _ad_hx!(A.Hx..., A.Ez..., A.hxy1..., nx, j, j, 0, -ay,
                    _ldc(C.bh_y..., j - 1), _ldc(C.ch_y..., j - 1), _ldc(C.sky..., j - 1))
        end
        _ad_hx!(A.Hx..., A.Ez..., N..., nx, p + 1, ny - p - 1, 0, -ay, 0.0, 0.0, 0.0)
        for j in (ny - p):(ny - 1)
            _ad_hx!(A.Hx..., A.Ez..., A.hxy2..., nx, j, j, ny - p - 1, -ay,
                    _ldc(C.bh_y..., j - 1), _ldc(C.ch_y..., j - 1), _ldc(C.sky..., j - 1))
        end
    end
    if p == 0
        _ad_hy!(A.Hy..., A.Ez..., A.T..., N..., N..., N..., N..., nx, 0, 1, nx - 1, 1, ny, 0, ax)
    else
        _ad_hy!(A.Hy..., A.Ez..., A.T..., A.hyx1..., C.bh_x..., C.ch_x..., C.skx..., nx, p, 1, p, 1, ny, 0, ax)
        _ad_hy!(A.Hy..., A.Ez..., A.T..., N..., N..., N..., N..., nx, p, p + 1, nx - p - 1, 1, ny, 0, ax)
        _ad_hy!(A.Hy..., A.Ez..., A.T..., A.hyx2..., C.bh_x..., C.ch_x..., C.skx..., nx, p, nx - p, nx - 1,
                1, ny, nx - p - 1, ax)
    end
    return nothing
end

# One rectangle of the electric update, split at the window: the rows below and above it
# and the columns beside it use the constant coefficients, the cells inside it the
# differentiated ones. `X` and `Y` are the CPML memories with their profiles, or
# `_NO_ARRAY` tuples.
# The constant-coefficient kernel of each kind for the box i0:i1 x j0:j1.
@inline function _ad_e_fixed_box!(A, C, g, X, xoff, Y, yoff, ry, bey, cey, i0, i1, j0, j1)
    (i0 > i1 || j0 > j1) && return nothing
    S = (A.Ez..., A.Pz..., A.Hy..., A.Hx..., A.T...)
    F = (C.fa..., C.fb..., C.fp..., C.c1..., C.c2...)
    if g.kind isa Val{:single} || g.kind isa Val{:poles}
        _ad_e_fixed!(S..., F..., X..., Y..., g.nx, g.pe, i0, i1, j0, j1, xoff, yoff, g.rdx, g.rdy, ry, bey, cey)
    else
        _ad_e_fixed_mp!(S..., F..., X..., Y..., g.nx, g.pe, i0, i1, j0, j1, xoff, yoff, g.rdx, g.rdy, ry, bey, cey,
                        g.kind, g.cells)
    end
    return nothing
end

# The window kernel of each kind for the box i0:i1 x j0:j1 with record offset rbase.
@inline function _ad_e_window_box!(A, C, g, w, X, xoff, Y, yoff, ry, bey, cey, i0, i1, j0, j1, rbase)
    S = (A.Ez..., A.Pz..., A.Hy..., A.Hx..., A.T..., A.W...)
    F = (C.fa..., C.fb..., C.fp..., C.c1..., C.c2...)
    nx, p, rdx, rdy = g.nx, g.pe, g.rdx, g.rdy
    if g.kind isa Val{:single}
        _ad_e_active!(S..., A.ca..., A.cb..., A.cp..., F..., X..., Y..., C.R1..., C.R2..., C.R3...,
                      nx, p, i0, i1, j0, j1, xoff, yoff, rdx, rdy, ry, bey, cey, rbase, w.len)
    elseif g.kind isa Val{:poles}
        _ad_e_active_pg!(S..., A.ca..., A.cb..., A.cp..., A.c1..., A.c2..., F..., X..., Y...,
                         C.R1..., C.R2..., C.R3..., C.RN..., nx, p, i0, i1, j0, j1, xoff, yoff, rdx, rdy,
                         ry, bey, cey, rbase, w.len)
    else
        _ad_e_active_mp!(S..., A.ca..., A.cb..., A.cp..., F..., X..., Y..., C.R1..., C.R2..., C.R3...,
                         nx, p, i0, i1, j0, j1, xoff, yoff, rdx, rdy, ry, bey, cey, rbase, w.len,
                         g.kind, g.cells, C.rq)
    end
    return nothing
end

@inline function _ad_e_rect!(A, C, g, w, slot, i0, i1, j0, j1, X, xoff, Y, yoff, ry, bey, cey)
    (i0 > i1 || j0 > j1) && return nothing
    if isnothing(w) || i1 < w.ilo || i0 > w.ihi || j1 < w.jlo || j0 > w.jhi
        _ad_e_fixed_box!(A, C, g, X, xoff, Y, yoff, ry, bey, cey, i0, i1, j0, j1)
        return nothing
    end
    a, b = max(j0, w.jlo), min(j1, w.jhi)
    l, r = max(i0, w.ilo), min(i1, w.ihi)
    _ad_e_fixed_box!(A, C, g, X, xoff, Y, yoff, ry, bey, cey, i0, i1, j0, a - 1)
    _ad_e_fixed_box!(A, C, g, X, xoff, Y, yoff, ry, bey, cey, i0, l - 1, a, b)
    _ad_e_window_box!(A, C, g, w, X, xoff, Y, yoff, ry, bey, cey, l, r, a, b,
                      slot + (a - w.jlo) * w.len + (l - w.ilo))
    _ad_e_fixed_box!(A, C, g, X, xoff, Y, yoff, ry, bey, cey, r + 1, i1, a, b)
    _ad_e_fixed_box!(A, C, g, X, xoff, Y, yoff, ry, bey, cey, i0, i1, b + 1, j1)
    return nothing
end

@inline function _ad_update_E!(A, C, g, w, slot)
    nx, ny, p, rdy = g.nx, g.ny, g.pe, g.rdy
    N = _NO_ARRAY
    X0 = (N..., N..., N..., N...)
    if p <= 1
        # A width-one layer affects only H; its E coefficients lie on fixed nodes.
        _ad_e_rect!(A, C, g, w, slot, 2, nx - 1, 2, ny - 1, X0, 0, N, 0, rdy, 0.0, 0.0)
        return nothing
    end
    X1 = (A.ezx1..., C.rkex..., C.be_x..., C.ce_x...)
    X2 = (A.ezx2..., C.rkex..., C.be_x..., C.ce_x...)
    lo_i, hi_i = max(2, p + 1), min(nx - 1, nx - p)
    lo_j, hi_j = max(2, p + 1), min(ny - 1, ny - p)
    for j in 2:p
        ry, by, cy = _ldc(C.rkey..., j - 1), _ldc(C.be_y..., j - 1), _ldc(C.ce_y..., j - 1)
        _ad_e_rect!(A, C, g, w, slot, 2, p, j, j, X1, 0, A.ezy1, 0, ry, by, cy)
        _ad_e_rect!(A, C, g, w, slot, lo_i, hi_i, j, j, X0, 0, A.ezy1, 0, ry, by, cy)
        _ad_e_rect!(A, C, g, w, slot, nx - p + 1, nx - 1, j, j, X2, nx - p, A.ezy1, 0, ry, by, cy)
    end
    _ad_e_rect!(A, C, g, w, slot, 2, p, lo_j, hi_j, X1, 0, N, 0, rdy, 0.0, 0.0)
    _ad_e_rect!(A, C, g, w, slot, lo_i, hi_i, lo_j, hi_j, X0, 0, N, 0, rdy, 0.0, 0.0)
    _ad_e_rect!(A, C, g, w, slot, nx - p + 1, nx - 1, lo_j, hi_j, X2, nx - p, N, 0, rdy, 0.0, 0.0)
    for j in (ny - p + 1):(ny - 1)
        ry, by, cy = _ldc(C.rkey..., j - 1), _ldc(C.be_y..., j - 1), _ldc(C.ce_y..., j - 1)
        _ad_e_rect!(A, C, g, w, slot, 2, p, j, j, X1, 0, A.ezy2, ny - p, ry, by, cy)
        _ad_e_rect!(A, C, g, w, slot, lo_i, hi_i, j, j, X0, 0, A.ezy2, ny - p, ry, by, cy)
        _ad_e_rect!(A, C, g, w, slot, nx - p + 1, nx - 1, j, j, X2, nx - p, A.ezy2, ny - p, ry, by, cy)
    end
    return nothing
end

# The source term of `_inject_source_debye!` (multipole: `_multipole_step!`) with the
# differentiated cb and, with pole gradients, c2 only inside the window.
@inline function _ad_inject!(A, C, g, source_value)
    s = g.source
    cb = g.source_active ? _ld(A.cb..., s) : _ldc(C.fb..., s)
    delta = _source_increment(cb, source_value, g.spacing)
    _st(A.Ez..., s, _ld(A.Ez..., s) + delta)
    if g.kind isa Val{:single}
        _st(A.Pz..., s, _ld(A.Pz..., s) + _ldc(C.c2..., s) * delta)
    elseif g.kind isa Val{:poles}
        c2 = g.source_active ? _ld(A.c2..., s) : _ldc(C.c2..., s)
        _st(A.Pz..., s, _ld(A.Pz..., s) + c2 * delta)
    else
        _ad_inject_poles!(A.Pz..., C.c2..., s, g.cells, delta, g.kind)
    end
    return nothing
end
@generated function _ad_inject_poles!(mP, pP, mc2, pc2, s, cells, delta, ::Val{N}) where {N}
    body = [:(let o = s + $(q - 1) * cells
                  _st(mP, pP, o, _ld(mP, pP, o) + _ldc(mc2, pc2, o) * delta)
              end) for q in 1:N]
    return Expr(:block, Expr(:meta, :inline), body..., :(return nothing))
end

@inline function _ad_step!(A, C, g, w, slot, source_value)
    _ad_update_H!(A, C, g)
    _ad_update_E!(A, C, g, w, slot)
    _ad_inject!(A, C, g, source_value)
    return nothing
end

# One step from whole arrays: `material` holds the differentiated coefficients, `fixed`
# their constant copies, `rows` the row buffer and the curl row of the window (length nx
# each), and `record` the window arrays (`e`, `q`, `p` and, with pole gradients, `n`),
# written from offset `slot`.
function _ad_step!(state, material, fixed, polarization, prof, config, rows, window, record,
                   slot, source_value, kind=Val(:single))
    A, C = _ad_arrays(state, material, rows), _ad_constants(fixed, polarization, prof, record)
    _ad_step!(A, C, _ad_geometry(config, state, kind, window), window, slot, source_value)
    return nothing
end

# The block loss of `_wave_block_loss!` for `_ad_step!`: steps lo:hi write the record
# from slot 0 on. `receivers` holds the zero-based offsets of the receiver cells.
function _ad_block_loss!(state, material, rows, fixed, polarization, prof, config, waveform,
                         observed, window, record, receivers, lo, hi, loss_parts, kind=Val(:single),
                         traces=nothing, seed_scale=1.0, groups=nothing)
    A, C = _ad_arrays(state, material, rows), _ad_constants(fixed, polarization, prof, record)
    g = _ad_geometry(config, state, kind, window)
    w = window
    cells = _ad_window_cells(w)
    wave, rx, E = _parts(waveform), _parts(receivers), A.Ez
    normal, tiny, raw_tiny = 0.0, 0.0, 0.0
    @inbounds for n in lo:hi
        _ad_step!(A, C, g, w, (n - lo) * cells, _ldc(wave..., n - 1))
        for r in eachindex(receivers)
            field = _ld(E..., _ldci(rx..., r - 1))
            # The trace of the forward part, which equals that of the forward solve: an
            # inversion driver takes the objective from it (`_ad_first_trial_misfit!`).
            traces === nothing || (traces[n, r] = field)
            if !isnothing(groups)
                normal, tiny = _grouped_receiver_loss((normal, tiny), field, observed, n, r, groups)
                continue
            end
            residual = field - observed[n, r]
            if _tiny_residual(residual)
                tiny += _half_square(residual * 0x1p64)
                raw_tiny += _half_square(residual)
            else
                normal += _half_square(residual)
            end
        end
    end
    loss_parts[1] = normal
    loss_parts[2] = tiny
    # Only the derivative uses this scale. The reported loss comes from loss_parts.
    return (normal + raw_tiny) * seed_scale
end

# ---- reverse sweep -----------------------------------------------------------------------

# The default schedule sweeps all steps in one block when their record fits in this many
# bytes, and otherwise uses the block length estimated by the continuous storage model.
const _AD_RECORD_BUDGET = 1 << 28

# Record values per window cell and step: the old field, the curl term and one old
# polarization per pole, with pole gradients also the new field.
_ad_record_values(npoles::Int, poles::Bool) = 2 + npoles + poles
_ad_record_step_bytes(cells::Int, npoles::Int=1, poles::Bool=false) =
    Base.checked_mul(sizeof(Float64) * _ad_record_values(npoles, poles), cells)

# Blocks of B steps hold nt/B saved states of S bytes and a record of B*R bytes, fewest
# at B = sqrt(nt*S/R). Every block length but nt costs one more forward solve.
function _ad_block_size(config::FDTDConfig, cells::Int, npoles::Int=1, poles::Bool=false)
    nt = config.nt
    per_step = _ad_record_step_bytes(cells, npoles, poles)
    (per_step == 0 || per_step <= _AD_RECORD_BUDGET ÷ nt) && return nt
    return clamp(round(Int, sqrt(nt * (_wave_state_bytes(config, npoles) / per_step))), 1, nt)
end

# Entry `k` of `scratch` as the record arrays of `n` cell steps; see `_reuse!`.
function _reuse_record!(scratch, k, n, npoles=1, poles=false)
    sizes = (n, n, n * npoles, poles ? n : 0)
    like = (; e=Float64[], q=Float64[], p=Float64[], n=Float64[])
    make() = NamedTuple{keys(like)}(map(m -> Vector{Float64}(undef, m), sizes))
    isnothing(scratch) && return make()
    k > length(scratch) && push!(scratch, nothing)
    kept = scratch[k]
    if kept isa typeof(like)
        # A shorter shot needs fewer entries. Keep the backing storage for
        # the next long shot, but report the payload of this block only.
        foreach(resize!, values(kept), sizes)
    else
        kept = scratch[k] = make()
    end
    return kept::typeof(like)
end

# The block sweep of `_checkpoint_blocks` for `_ad_step!`. The forward pass stores the
# block boundaries with the production step; each block then runs Enzyme on
# `_ad_block_loss!`, whose forward part writes the record of the block. The returned
# `dmaterial` is valid until the next call with the same scratch.
# `kind` selects the step (see `_ad_geometry`); `step` is the production step that
# stores the block boundaries, called with `polarization`, or with `material` itself
# when `polarization` is `nothing` (kind :poles). An `nt x nreceiver` matrix `traces`
# receives the receiver traces of the forward parts; every step lies in one block.
function _ad_sweep(state, material, polarization, profiles, config, waveform, obs, mask,
                   schedule, scratch=nothing; kind=Val(:single), step=_wave_step!, traces=nothing, seed_mode=:auto)
    window = _ad_window(config, mask)
    cells = _ad_window_cells(window)
    # Evaluate these scales in the same arithmetic as the native step.
    prof = _field_mode_2d(_ad_profiles, config.dt, config, profiles)
    nx = config.nx
    npoles = kind isa Val{:single} || kind isa Val{:poles} ? 1 : typeof(kind).parameters[1]
    boundary_polarization = isnothing(polarization) ? material : polarization
    dstate = _reuse!(scratch, 1, state)
    dmaterial = _reuse!(scratch, 2, material)
    fixed = _reuse!(scratch, 3, material)
    rows = _reuse!(scratch, 4, (; buffer=Vector{Float64}(undef, nx), work=Vector{Float64}(undef, nx)))
    drows = _reuse!(scratch, 5, rows)
    record = _reuse_record!(scratch, 6, cells * schedule.block_size, npoles, kind isa Val{:poles})
    receivers = [(config.rx_iy[r] - 1) * nx + config.rx_ix[r] - 1 for r in eachindex(config.rx_ix)]
    groups = _collocated_receivers(config)
    foreach(a -> fill!(a, 0.0), dstate)
    foreach(a -> fill!(a, 0.0), dmaterial)
    foreach(a -> fill!(a, 0.0), drows)
    _copy_arrays!(fixed, material)
    # A late, exactly fitted pulse can erase an earlier gradient if its
    # peak alone selects a small seed. For extreme drives only, probe the
    # residuals against the fields and sources up to their own step.
    peak = maximum(abs, waveform)
    # A first arrival can have a subnormal coefficient derivative and a
    # normal relaxation-time derivative. Use the larger seed throughout
    # the range that already admits it without a scale probe.
    shift, replayed_steps = if seed_mode === :unit
        (0, 0)
    elseif seed_mode === :high || peak <= 0x1p256
        (128, 0)
    elseif peak > 0x1p450 || any(x -> 0 < abs(x) < 0x1p-450, waveform)
        choice = _field_mode_2d(config.dt) do
            amplitude = 0.0
            for n in eachindex(waveform)
                step(state, material, profiles, config, waveform[n], boundary_polarization, _ROWS)
                amplitude = max(amplitude, abs(waveform[n]), maximum(abs, state.Ez))
                for r in eachindex(receivers)
                    residual = state.Ez[receivers[r] + 1] - obs[n, r]
                    # Reserve a factor of 2^256 for the material pullback
                    # after applying the larger seed (2^128).
                    amplitude * abs(residual) >= 0x1p640 && return (-128, n)
                end
            end
            return (128, config.nt)
        end
        foreach(a -> fill!(a, 0.0), state)
        choice
    else
        (0, 0)
    end
    extra = _line_current_seed(config, peak, obs)
    extra > 0 && (shift = max(shift, extra))
    checkpoints = Vector{typeof(state)}(undef, schedule.checkpoints)
    _field_mode_2d(config.dt) do
        for b in eachindex(checkpoints)
            for n in ((b - 1) * schedule.block_size + 1):(b * schedule.block_size)
                _count_point(_POINT_AD_STEP_2D, 1, 0)
                step(state, material, profiles, config, waveform[n], boundary_polarization, _ROWS)
                _count_point(_POINT_AD_STEP_2D, 1, 1)
            end
            if b == length(checkpoints)
                checkpoints[b] = state
            else
                checkpoints[b] = _reuse!(scratch, b + 7, state)
                _count_point(_POINT_AD_COPY_2D, 1, 0)
                _copy_arrays!(checkpoints[b], state)
                _count_point(_POINT_AD_COPY_2D, 1, 1)
            end
        end
    end

    checkpoint_bytes = sum(boundary -> sum(sizeof, boundary), checkpoints; init=0)
    loss_parts = (0.0, 0.0)
    block_parts = zeros(2)
    # The coefficient cotangents multiply a field by a residual. At extreme
    # amplitudes this product can underflow, or its division by the
    # material denominator can overflow. Keep one binary scale across all
    # blocks, including their terminal cotangents, through the material VJP.
    seed_scale = ldexp(1.0, shift)
    for b in schedule.nblocks:-1:1
        start = if b == 1
            # A one-block sweep still has its zero initial state.
            isempty(checkpoints) || foreach(a -> fill!(a, 0.0), state)
            state
        else
            checkpoints[b - 1]
        end
        lo = (b - 1) * schedule.block_size + 1
        hi = lo + min(schedule.block_size - 1, config.nt - lo)
        _count_point(_POINT_AD_BLOCK_2D, hi - lo + 1, 0)
        _field_mode_2d(config.dt) do
            # Inference sees the window of a nonempty mask with an abstract type (its
            # source flag is a value type), so this call dispatches at run time. Hiding
            # the empty window as well keeps inference from compiling a derivative for
            # a mask without interior cells, once for each receiver-group type.
            Enzyme.autodiff(
                Enzyme.Reverse, _ad_block_loss!, Enzyme.Active,
                Enzyme.Duplicated(start, dstate), Enzyme.Duplicated(material, dmaterial),
                Enzyme.Duplicated(rows, drows), Enzyme.Const(fixed), Enzyme.Const(polarization),
                Enzyme.Const(prof), Enzyme.Const(config), Enzyme.Const(waveform), Enzyme.Const(obs),
                Enzyme.Const(_uninferred(window)), Enzyme.Const(record), Enzyme.Const(receivers),
                Enzyme.Const(lo), Enzyme.Const(hi),
                Enzyme.Const(block_parts), Enzyme.Const(kind), Enzyme.Const(traces),
                Enzyme.Const(seed_scale), Enzyme.Const(groups))
        end
        _count_point(_POINT_AD_BLOCK_2D, hi - lo + 1, 1)
        loss_parts = (loss_parts[1] + block_parts[1], loss_parts[2] + block_parts[2])
        if b < schedule.nblocks
            replayed_steps += hi - lo + 1
        end
    end
    stats = (; checkpoints=length(checkpoints), checkpoint_bytes, replayed_steps,
               record_bytes=sum(sizeof, record))
    return (; misfit=_checked_waveform_loss(_receiver_loss(loss_parts)), dmaterial, stats, shift)
end

_ad_components(g::AbstractVector) = (g,)
_ad_components(g::NamedTuple) = values(g)

# The derivative at a line source contains I/(dx*dy) before the
# constitutive pullback restores one power of cb for permittivity and
# two for conductivity. A large time step can put both derivatives in
# range even when the seeded current density itself would round to zero.
function _line_current_seed(config, peak, obs)
    config.dt > 0x1p62 * eps0 && !iszero(peak) || return 0
    density = exponent(peak) + 1 - exponent(config.dx) - exponent(config.dy)
    density < -450 || return 0
    gain = exponent(config.dt) + 2 - exponent(eps0)
    field = gain + density
    # Read wide samples through the ordinary receiver conversion. Only
    # steps after the first propagate a cotangent to an earlier update.
    residual = propagated = field
    for r in axes(obs, 2), n in axes(obs, 1)
        datum = _receiver_residual(0.0, obs[n, r])
        iszero(datum) && continue
        power = exponent(datum) + 1
        residual = max(residual, power)
        n > 1 && (propagated = max(propagated, power))
    end
    # Reserve 64 exponent bits for sums and local amplification. The
    # material pullback can reach cb*E times the seeded residual. Across
    # steps the field transpose also forms cb times that residual.
    reserve = max(residual, residual + gain + field, propagated + gain)
    shift = clamp(min(2gain + 64, 960 - reserve), 0, 960)
    # Spend the margin if a potentially normal physical derivative
    # would otherwise rely on a tiny coefficient cotangent. Four bits
    # cover the separate exponent estimates for I, dx, dy and the datum.
    power = density + residual
    if power + shift < -1018 && power + 2gain >= -1022
        shift = max(shift, min(-1018 - power, 1022 - reserve, 1022))
        power + shift >= (get_zero_subnormals() ? -1018 : -1070) ||
            throw(DomainError(peak, "line current density is outside the 2D adjoint range"))
    end
    return shift
end

# The same shot can contain a large derivative at the transmitter and a
# tiny derivative at a receiver reached only by an earlier pulse. One
# common scale need not suffice for both. In that case reuse the scratch
# arrays for a second sweep. Combine only the final material gradients,
# since the material pullback itself can overflow with the larger seed.
function _scaled_ad_gradient(evaluate::F, waveform, schedule) where F
    gradient, blocks = evaluate(:auto)
    stats = blocks.stats
    components = _ad_components(gradient)
    # A high seed can overflow the coefficient pullback even when its
    # physical gradient fits. Preserve every finite high-seed component.
    if blocks.shift > 0 && all(g -> all(isfinite, g), components)
        return (; blocks.misfit, gradient, schedule, stats)
    end
    # The unit seed can also lose a small coefficient derivative before
    # the material pullback amplifies it. Include zeros in both checks.
    # The 2^-450 drive margin squared is
    # 2^-900 in the seeded gradient, or 2^-772 after undoing the 2^-128 seed.
    if blocks.shift > 0 || any(g -> any(x -> abs(x) < 0x1p-772, g), components)
        second, extra = evaluate(blocks.shift > 0 ? :unit : :high)
        for (dst, src) in zip(components, _ad_components(second))
            if blocks.shift > 0
                @. dst = ifelse(isfinite(dst), dst, src)
            else
                @. dst = ifelse(isfinite(src), src, dst)
            end
        end
        repeated = stats.replayed_steps + length(waveform) + extra.stats.replayed_steps
        stats = (; stats..., replayed_steps=repeated)
    end
    foreach(_checked_material_gradient, components)
    return (; blocks.misfit, gradient, schedule, stats)
end
