using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using FFTW
using Interpolations
using Plots
using Printf
using Random
using QTTQFT

#=
ガウス型複数ピーク軌道に対する QTT vs FFT 比較（キャッシュ版）

効率化の施策:
  - QTT 側: K, K̂, QFT MPO は phi/psi に依存しないので `precompute_kernel` で
           1 度だけ計算してキャッシュし、ピーク配置ごとに再利用する。
  - FFT 側: 同様に K_pad の FFT を 1 度だけ計算してキャッシュする。
=#

ENV["GKSwstype"] = "100"

params = QTTQFT.CoulombParams(R=20, L=60.0, epsilon=0.1, tol=1e-8)
N_qtt = 2^params.R

println("=== Multi-peak Gaussian: QTT vs FFT (cached) ===")
println("R=$(params.R), N=$N_qtt, L=$(params.L), ε=$(params.epsilon)\n")

# ---------- 軌道生成 ----------
function make_multi_gaussian(centers, alphas)
    f(r) = sum((2α / π)^(1 / 4) * exp(-α * (r - μ)^2) for (α, μ) in zip(alphas, centers))
    return f
end

function make_peaks(n_peaks, rng; half_span=12.5)
    # 等間隔配置 + 微小ジッタ。ピーク数によらず [-half_span, half_span] に収める。
    if n_peaks == 1
        centers = [0.5 * (rand(rng) - 0.5)]
    else
        step = 2half_span / (n_peaks - 1)
        centers = collect(range(-half_span, half_span, length=n_peaks))
        centers .+= 0.3 * step * (rand(rng, n_peaks) .- 0.5)
    end
    alphas = 0.8 .+ 0.6 .* rand(rng, n_peaks)
    return centers, alphas
end

# ---------- FFT キャッシュ ----------
struct FFTKernelCache
    fft_K_pad::Vector{ComplexF64}
    N_fft::Int
    L::Float64
    dx_f::Float64
    x_f::Vector{Float64}
end

function precompute_fft_kernel(N_fft, L, epsilon)
    dx_f = L / N_fft
    x_f = [-L / 2 + (n - 1) * dx_f for n in 1:N_fft]
    K_pad = zeros(2N_fft)
    for n in 0:N_fft-1
        K_pad[n+1] = 1.0 / sqrt((n * dx_f)^2 + epsilon^2)
    end
    for n in 1:N_fft
        K_pad[2N_fft-n+1] = 1.0 / sqrt((n * dx_f)^2 + epsilon^2)
    end
    return FFTKernelCache(fft(K_pad), N_fft, L, dx_f, x_f)
end

function fft_solve_cached(phi_func, psi_func, x_sample, cache::FFTKernelCache)
    rho_f = phi_func.(cache.x_f) .* psi_func.(cache.x_f)
    rho_pad = zeros(2cache.N_fft)
    rho_pad[1:cache.N_fft] .= rho_f
    V_full = real.(ifft(cache.fft_K_pad .* fft(rho_pad))) .* cache.dx_f
    V_vals = V_full[1:cache.N_fft]
    itp = linear_interpolation(cache.x_f, V_vals)
    return itp.(x_sample)
end

# ---------- キャッシュ構築 ----------
println("[Precompute] QTT kernel (K, K̂, QFT MPO) ...")
t_qtt_cache = @elapsed kernel = precompute_kernel(params)
@printf("  done: %.2f s (K_tci=%.2f  qft_mpo=%.2f  K_hat=%.2f)\n",
    t_qtt_cache,
    kernel.timings[:K_tci], kernel.timings[:qft_mpo], kernel.timings[:K_hat])
@printf("  K max rank = %d\n\n", maximum(kernel.K_rank))

N_fft_compare = 2048
println("[Precompute] FFT kernel (N=$N_fft_compare) ...")
t_fft_cache = @elapsed fft_cache = precompute_fft_kernel(N_fft_compare, params.L, params.epsilon)
@printf("  done: %.2f ms\n\n", t_fft_cache * 1000)

# ---------- 各ピーク数で実行 ----------
n_peaks_list = [1, 2, 4, 8, 16, 32]
x_sample = collect(range(-15.0, 15.0, length=300))

struct RunResult
    n_peaks::Int
    max_rank::Int
    n_params::Int
    err_qtt::Float64
    err_fft::Float64
    t_qtt::Float64
    t_fft::Float64
    V_qtt::Vector{Float64}
    V_fft::Vector{Float64}
    V_ref::Vector{Float64}
end

runs = RunResult[]

for n_peaks in n_peaks_list
    # シードをピーク数ごとに固定 → 再現性
    rng_phi = MersenneTwister(1000 + n_peaks)
    rng_psi = MersenneTwister(2000 + n_peaks)
    centers_phi, alphas_phi = make_peaks(n_peaks, rng_phi)
    centers_psi, alphas_psi = make_peaks(n_peaks, rng_psi)

    println("--- n_peaks = $n_peaks ---")
    phi_func = make_multi_gaussian(centers_phi, alphas_phi)
    psi_func = make_multi_gaussian(centers_psi, alphas_psi)

    # QTT (キャッシュ利用)
    print("  QTT (cached kernel) ... ")
    result = coulomb_qtt_pipeline(phi_func, psi_func, params; kernel_cache=kernel)
    @printf("done (%.2f s)  step1=%.2f step2=%.2f step4=%.2f step5=%.2f step6=%.2f\n",
        result.timings[:total],
        result.timings[:step1], result.timings[:step2],
        result.timings[:step4], result.timings[:step5], result.timings[:step6])

    V_qtt = QTTQFT.evaluate(result, x_sample)
    mr = QTTQFT.max_rank(result)
    np = QTTQFT.n_params(result)

    # FFT (キャッシュ利用)
    print("  FFT (cached kernel) ... ")
    t_fft = @elapsed V_fft = fft_solve_cached(phi_func, psi_func, x_sample, fft_cache)
    @printf("done (%.2f ms)\n", t_fft * 1000)

    # 参照解 (直接数値積分)
    print("  Reference (direct) ... ")
    t_ref = @elapsed V_ref = direct_integrate(phi_func, psi_func, x_sample;
        epsilon=params.epsilon)
    @printf("done (%.2f s)\n\n", t_ref)

    V_ref_max = maximum(abs.(V_ref))
    err_qtt = maximum(abs.(V_qtt .- V_ref)) / V_ref_max
    err_fft = maximum(abs.(V_fft .- V_ref)) / V_ref_max

    push!(runs, RunResult(n_peaks, mr, np, err_qtt, err_fft,
        result.timings[:total], t_fft, V_qtt, V_fft, V_ref))
end

# ---------- サマリー ----------
println("=== Summary (FFT N=$N_fft_compare) ===")
println("  peaks | max rank | params (~) | QTT rel.err | FFT rel.err |  QTT time |  FFT time")
println("  ──────|──────────|────────────|─────────────|─────────────|───────────|──────────")
for r in runs
    @printf("  %5d | %8d | %10d | %11.2e | %11.2e | %7.2f s | %6.2f ms\n",
        r.n_peaks, r.max_rank, r.n_params,
        r.err_qtt, r.err_fft,
        r.t_qtt, r.t_fft * 1000)
end
@printf("\n  QTT kernel cache build: %.2f s (amortized over %d runs)\n",
    t_qtt_cache, length(runs))
@printf("  FFT kernel cache build: %.2f ms\n", t_fft_cache * 1000)

# ---------- プロット ----------
plots_V   = Plots.Plot[]
plots_err = Plots.Plot[]

for r in runs
    err_qtt_abs = max.(abs.(r.V_qtt .- r.V_ref), 1e-16)
    err_fft_abs = max.(abs.(r.V_fft .- r.V_ref), 1e-16)
    V_ref_max   = maximum(abs.(r.V_ref))

    p1 = plot(x_sample, r.V_qtt,
        label="QTT (~$(r.n_params))", lw=2, color=:steelblue,
        title="peaks=$(r.n_peaks)  rank=$(r.max_rank)",
        xlabel="x", ylabel="V(x)", legend=:topright, legendfontsize=6)
    plot!(p1, x_sample, r.V_fft,
        label="FFT (N=$N_fft_compare)", lw=2, ls=:dash, color=:darkorange)
    plot!(p1, x_sample, r.V_ref,
        label="Direct", lw=1, ls=:dot, color=:red, alpha=0.7)
    push!(plots_V, p1)

    p2 = plot(x_sample, err_qtt_abs ./ V_ref_max,
        label=@sprintf("QTT (%.1e)", r.err_qtt),
        lw=2, yscale=:log10, color=:steelblue,
        title="rel. err  peaks=$(r.n_peaks)",
        xlabel="x", ylabel="|ΔV|/max|V|",
        legend=:bottomright, legendfontsize=6,
        ylims=(1e-12, 1e0))
    plot!(p2, x_sample, err_fft_abs ./ V_ref_max,
        label=@sprintf("FFT (%.1e)", r.err_fft),
        lw=2, ls=:dash, color=:darkorange)
    push!(plots_err, p2)
end

n_col = length(n_peaks_list)
p_all = plot(plots_V..., plots_err...,
    layout=(2, n_col),
    size=(360 * n_col, 640),
    margin=4Plots.mm)
savefig(p_all, joinpath(@__DIR__, "..", "multi_peak_comparison.png"))
println("\nPlot saved: multi_peak_comparison.png")

# ---------- スケーリング分析 ----------
p_scale = plot(
    [r.n_peaks for r in runs], [r.max_rank for r in runs],
    marker=:circle, lw=2, label="QTT max rank", xlabel="n_peaks",
    ylabel="value", title="Scaling with n_peaks", xscale=:log2)
plot!(p_scale, [r.n_peaks for r in runs], [r.t_qtt for r in runs],
    marker=:square, lw=2, label="QTT time [s]", yscale=:log10)
plot!(p_scale, [r.n_peaks for r in runs], [r.t_fft * 1000 for r in runs],
    marker=:diamond, lw=2, label="FFT time [ms]")
savefig(p_scale, joinpath(@__DIR__, "..", "multi_peak_scaling.png"))
println("Plot saved: multi_peak_scaling.png")
