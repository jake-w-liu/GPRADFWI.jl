using GPRADFWI, Test
import Enzyme

# Go through a caller so Enzyme dispatches to the rule of the inner function.
_drive_objective(b, c, x, seed) = seed * GPRADFWI._yee3_drive_term(b, c, x)

@testset "Source drive reverse, all scalar activity patterns" begin
    for T in (Float32, Float64)
        tiny = nextfloat(zero(T))
        large = ldexp(one(T), exponent(floatmax(T))-3)
        small = inv(large)
        for (b,c,v,f,d) in ((T(2), T(7), T(3), zero(T), T(-4)),
                            (T(2), T(7), T(3), T(0.5), T(4)),
                            (large, zero(T), tiny, zero(T), one(T)),
                            (large, zero(T), small, small, T(32)),
                            (large, zero(T), tiny, tiny, T(32)),
                            (T(3), T(2), T(4), T(-0.0), zero(T)))
            x = GPRADFWI._Yee3Drive(v, f)
            B,C,V,F,D = BigFloat.((b,c,v,f,d))
            # Differentiate the executed branch. A zero factor encodes the
            # unscaled drive, so this branch does not depend on the factor.
            db = D * (C - (iszero(f) ? V : F*V/16))
            dx = GPRADFWI._Yee3Drive(T(-D*B*(iszero(f) ? 1 : F/16)),
                                     iszero(f) ? zero(T) : T(-D*B*V/16))
            expected = (T(db), T(D*B), dx)
            for mask in 0:7
                active(i) = !iszero(mask & (1 << (i-1)))
                args = ntuple(i -> (active(i) ? Enzyme.Active : Enzyme.Const)((b,c,x)[i]), 3)
                derivs = only(Enzyme.autodiff(Enzyme.Reverse, _drive_objective, Enzyme.Active,
                                              args..., Enzyme.Const(d)))
                for i in 1:3
                    if !active(i)
                        @test derivs[i] === nothing
                    elseif i == 3
                        @test derivs[i].value == dx.value
                        @test derivs[i].factor == dx.factor
                    else
                        @test derivs[i] == expected[i]
                    end
                end
            end
        end
    end
end
