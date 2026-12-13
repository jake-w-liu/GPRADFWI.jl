using LinearAlgebra

# Parseval's identity gives the full energy of the unnormalized DFT. Stop
# once the clean gathers together reach 99%, using the same bins for the echo.
function band_statistics(clean, scattered)
    nt = size(first(clean), 1)
    total(gathers) = nt * sum(g -> sum(abs2, g), gathers)
    data, echo = total(clean), total(scattered)
    data > 0 && echo > 0 || error("the clean data and the scattered field must have positive energy")
    kernel = Vector{ComplexF64}(undef, nt)
    energy(g) = sum(trace -> abs2(dot(kernel, trace)), eachcol(g))
    d, s = 0.0, 0.0
    for k in 0:(nt ÷ 2)
        kernel .= cis.(-2pi * k .* (0:nt-1) ./ nt)
        weight = (k == 0 || 2k == nt) ? 1 : 2
        d += weight * sum(energy, clean)
        s += weight * sum(energy, scattered)
        d >= 0.99 * data && return k, d/data, s/echo, echo/data
    end
    error("the spectrum does not recover the clean data energy")
end
