# Share of the white noise of exp_noise.jl that lies within the band of the data. The noise
# is added to every sample, so it is white up to the Nyquist frequency of the time step,
# which lies far above the band of the wavelet. The band is the range of frequencies below
# which 99% of the energy of the clean data of all shots lies. The signal-to-noise ratios
# within the band follow from the nominal ones, which exp_noise.jl sets against the whole gather.
include("common.jl")
ctx = Primary.build_full_domain_context()
host = Primary.build_initial_model(ctx)
cfg = first(ctx.configs)
nt, dt = cfg.nt, cfg.dt
bins = 0:(nt ÷ 2)
# Energy of the traces of a gather at each frequency of the discrete Fourier transform.
function spectrum(gather)
    energy = zeros(length(bins))
    n = 0:(nt - 1)
    for (b, k) in enumerate(bins)
        kernel = cis.(-2pi * k .* n ./ nt)
        # A frequency and its negative hold the same energy; zero and Nyquist stand alone.
        weight = (k == 0 || 2k == nt) ? 1 : 2
        energy[b] = weight * sum(trace -> abs2(dot(kernel, trace)), eachcol(gather))
    end
    return energy
end
data = sum(spectrum, ctx.obs_datas_clean)
scattered = sum(k -> spectrum(ctx.obs_datas_clean[k] .- run_forward!(ctx.configs[k], host..., ctx.src_waveforms[k])),
                eachindex(ctx.configs))
edge = findfirst(>=(0.99), cumsum(data) ./ sum(data))
k = bins[edge]
# White noise holds the same energy at each of the nt frequencies: 2k+1 of them lie within the band.
noise_share = (2k + 1) / nt
data_share = sum(data[1:edge]) / sum(data)
scattered_share = sum(scattered[1:edge]) / sum(scattered)
rows = map((60, 50, 40, 30, 20, 10)) do snr
    scattered_snr = snr + 10log10(sum(scattered) / sum(data))
    (; snr_db=snr, band_hz=k / (nt * dt), nyquist_hz=1 / (2dt), noise_share_in_band=noise_share,
       data_share_in_band=data_share, scattered_share_in_band=scattered_share,
       band_snr_db=snr + 10log10(data_share / noise_share), scattered_snr_db=scattered_snr,
       scattered_band_snr_db=scattered_snr + 10log10(scattered_share / noise_share))
end
write_rows(joinpath(DATA, "noise_band.csv"), collect(rows);
           comment=provenance() * "; $nt samples of $dt s; band: 99% of the energy of the clean data")
foreach(println, rows)
