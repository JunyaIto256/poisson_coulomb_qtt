using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using FFTW
using Interpolations
using Plots
using Printf
using QTTQFT

#=
等間隔原子配列の1次元クーロン積分: QTT vs FFT 比較

物理設定:
  - N_atoms 個の原子を格子定数 A_LATTICE で等間隔に配置（1次元結晶モデル）
  - s 軌道のみ考慮（重なりなし，ガウス型）
      φ(x) = ψ(x) = Σ_k (2α/π)^(1/4) exp(-α(x - xₖ)²)
  - no-overlap 条件: αa² = 11.25 >> 1 → 異なる原子の軌道は無視できるほど重ならない
  - ρ(x) = φ(x)²         電子密度（Hadamard 積）
  - V(x) = ∫ ρ(x')/|x-x'|_ε dx'  ハートリーポテンシャル

比較:
  - 原子数 N_atoms = 1, 2, 4, 8, 16, 32 で QTT と FFT の精度・速度を比較
  - QTT カーネルキャッシュで K, K̂, QFT MPO を全ケースで共有（高速化）
  - ρ(x) の空間分布と V(x) の比較をプロット
=#

ENV["GKSwstype"] = "100"

# ========== 物理・計算パラメータ ==========
const ALPHA     = 5.0   # Gaussian 幅パラメータ（σ = 1/√(2α) ≈ 0.32）
const A_LATTICE = 1.5   # 格子定数（αa² = 5.0 × 1.5² = 11.25 >> 1）

params = QTTQFT.CoulombParams(R=20, L=120.0, epsilon=0.1, tol=1e-8)
N_qtt = 2^params.R

const N_atoms_list = [1, 2, 4, 8, 16, 32]
const N_fft_compare = 8192  # L=120 でも dx_fft≈0.015 を維持するため

println("=== Equispaced 1D atoms: Hartree potential via QTT vs FFT ===")
println("R=$(params.R), N=$N_qtt, L=$(params.L), ε=$(params.epsilon)")
@printf("s-orbital: α=%.1f (σ≈%.3f), lattice const a=%.1f (αa²=%.2f)\n\n",
    ALPHA, 1 / sqrt(2ALPHA), A_LATTICE, ALPHA * A_LATTICE^2)

# ========== 等間隔軌道生成 ==========
"""
    make_equispaced_orbital(n_atoms) -> (phi, centers)

n_atoms 個の原子を格子定数 A_LATTICE で [-span/2, span/2] に対称配置した
s 軌道（ガウス型）の重ね合わせを返す。
"""
function make_equispaced_orbital(n_atoms, alpha=ALPHA, a_lattice=A_LATTICE)
    centers = if n_atoms == 1
        [0.0]
    else
        half_span = (n_atoms - 1) * a_lattice / 2
        collect(range(-half_span, half_span; length=n_atoms))
    end
    phi(x) = sum((2alpha / π)^(1 / 4) * exp(-alpha * (x - xk)^2) for xk in centers)
    return phi, centers
end

# ========== FFT カーネルキャッシュ ==========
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

# ========== キャッシュ構築 ==========
println("[Precompute] QTT kernel (K, K̂, QFT MPO) ...")
t_qtt_cache = @elapsed kernel = precompute_kernel(params)
@printf("  done: %.2f s  (K_tci=%.2f  qft_mpo=%.2f  K_hat=%.2f)\n",
    t_qtt_cache,
    kernel.timings[:K_tci], kernel.timings[:qft_mpo], kernel.timings[:K_hat])
@printf("  K max rank = %d\n\n", maximum(kernel.K_rank))

println("[Precompute] FFT kernel (N=$N_fft_compare) ...")
t_fft_cache = @elapsed fft_cache = precompute_fft_kernel(N_fft_compare, params.L, params.epsilon)
@printf("  done: %.2f ms\n\n", t_fft_cache * 1000)

# ========== 各原子数で計算 ==========
x_sample = collect(range(-25.0, 25.0; length=500))

struct RunResult
    n_atoms::Int
    centers::Vector{Float64}
    max_rank::Int
    n_params::Int
    err_qtt::Float64
    err_fft::Float64
    t_qtt::Float64
    t_fft::Float64
    rho_vals::Vector{Float64}
    V_qtt::Vector{Float64}
    V_fft::Vector{Float64}
    V_ref::Vector{Float64}
end

runs = RunResult[]

for n_atoms in N_atoms_list
    phi, centers = make_equispaced_orbital(n_atoms)

    span_str = n_atoms > 1 ? @sprintf("%.1f", (n_atoms - 1) * A_LATTICE) : "0.0"
    println("--- n_atoms = $n_atoms  (lattice span = $span_str) ---")
    center_str = if n_atoms <= 6
        string(round.(centers; digits=2))
    else
        @sprintf("[%.2f, ..., %.2f]", centers[1], centers[end])
    end
    println("  centers: $center_str")

    rho_vals = phi.(x_sample) .^ 2

    # QTT（φ = ψ; カーネルキャッシュ再利用）
    print("  QTT (cached kernel) ... ")
    result = coulomb_qtt_pipeline(phi, phi, params; kernel_cache=kernel)
    @printf("done (%.2f s)  step1=%.2f  step2=%.2f  step4=%.2f  step5=%.2f  step6=%.2f\n",
        result.timings[:total],
        result.timings[:step1], result.timings[:step2],
        result.timings[:step4], result.timings[:step5], result.timings[:step6])

    V_qtt = QTTQFT.evaluate(result, x_sample)
    mr    = QTTQFT.max_rank(result)
    np    = QTTQFT.n_params(result)

    # FFT
    print("  FFT (cached kernel, N=$N_fft_compare) ... ")
    t_fft = @elapsed V_fft = fft_solve_cached(phi, phi, x_sample, fft_cache)
    @printf("done (%.2f ms)\n", t_fft * 1000)

    # 参照解（直接数値積分）
    print("  Reference (direct integration) ... ")
    t_ref = @elapsed V_ref = direct_integrate(phi, phi, x_sample; epsilon=params.epsilon)
    @printf("done (%.2f s)\n\n", t_ref)

    V_ref_max = maximum(abs.(V_ref))
    err_qtt = maximum(abs.(V_qtt .- V_ref)) / V_ref_max
    err_fft = maximum(abs.(V_fft .- V_ref)) / V_ref_max

    push!(runs, RunResult(
        n_atoms, centers, mr, np,
        err_qtt, err_fft,
        result.timings[:total], t_fft,
        rho_vals, V_qtt, V_fft, V_ref,
    ))
end

# ========== サマリーテーブル ==========
println("=== Summary  (FFT N=$N_fft_compare, α=$(ALPHA), a=$(A_LATTICE)) ===")
println("  n_atoms | max rank | params (~) | QTT rel.err | FFT rel.err |  QTT time |  FFT time")
println("  ────────|──────────|────────────|─────────────|─────────────|───────────|──────────")
for r in runs
    @printf("  %7d | %8d | %10d | %11.2e | %11.2e | %7.2f s | %6.2f ms\n",
        r.n_atoms, r.max_rank, r.n_params,
        r.err_qtt, r.err_fft,
        r.t_qtt, r.t_fft * 1000)
end
@printf("\n  QTT kernel cache build: %.2f s (amortized over %d runs)\n",
    t_qtt_cache, length(runs))
@printf("  FFT kernel cache build: %.2f ms\n", t_fft_cache * 1000)

# ========== プロット 1: 電子密度と V(x) 比較 ==========
plots_rho = Plots.Plot[]
plots_V   = Plots.Plot[]

for r in runs
    # 電子密度 ρ(x) = φ(x)²
    p_rho = plot(x_sample, r.rho_vals;
        lw=2, color=:forestgreen,
        title="n=$(r.n_atoms)  a=$(A_LATTICE)",
        xlabel="x", ylabel="ρ(x) = φ(x)²",
        legend=false)
    # 原子位置を縦破線で表示
    vline!(p_rho, r.centers; color=:gray, alpha=0.4, ls=:dash, lw=0.7, label=false)
    push!(plots_rho, p_rho)

    # ハートリーポテンシャル V(x)
    p_V = plot(x_sample, r.V_qtt;
        label="QTT (~$(r.n_params))", lw=2, color=:steelblue,
        title="rank=$(r.max_rank)  QTT err=$(round(r.err_qtt; sigdigits=2))",
        xlabel="x", ylabel="V(x)",
        legend=:topright, legendfontsize=6)
    plot!(p_V, x_sample, r.V_fft;
        label="FFT (N=$N_fft_compare)", lw=2, ls=:dash, color=:darkorange)
    plot!(p_V, x_sample, r.V_ref;
        label="Direct", lw=1, ls=:dot, color=:red, alpha=0.7)
    push!(plots_V, p_V)
end

n_col = length(N_atoms_list)
p_all = plot(plots_rho..., plots_V...;
    layout=(2, n_col),
    size=(360 * n_col, 640),
    margin=4Plots.mm)
savefig(p_all, joinpath(@__DIR__, "..", "equispaced_atoms_comparison.png"))
println("\nPlot saved: equispaced_atoms_comparison.png")

# ========== プロット 2: スケーリング分析 ==========
n_atoms_vals = [r.n_atoms for r in runs]

p_scale = plot(
    n_atoms_vals, [r.max_rank for r in runs];
    marker=:circle, lw=2, color=:steelblue,
    label="QTT max rank",
    xlabel="n_atoms", ylabel="value",
    title="Scaling with n_atoms  (α=$(ALPHA), a=$(A_LATTICE))",
    xscale=:log2, yscale=:log10,
    legend=:topleft)
plot!(p_scale, n_atoms_vals, [r.t_qtt for r in runs];
    marker=:square, lw=2, color=:darkorange,
    label="QTT time [s]")
plot!(p_scale, n_atoms_vals, [r.t_fft * 1000 for r in runs];
    marker=:diamond, lw=2, color=:gray,
    label="FFT time [ms]")

p_err = plot(
    n_atoms_vals, [r.err_qtt for r in runs];
    marker=:circle, lw=2, color=:steelblue,
    label="QTT rel.err",
    xlabel="n_atoms", ylabel="relative error",
    title="Accuracy vs n_atoms",
    xscale=:log2, yscale=:log10,
    legend=:topleft)
plot!(p_err, n_atoms_vals, [r.err_fft for r in runs];
    marker=:square, lw=2, color=:darkorange,
    label="FFT rel.err (N=$N_fft_compare)")

p_scaling = plot(p_scale, p_err;
    layout=(1, 2),
    size=(900, 400),
    margin=5Plots.mm)
savefig(p_scaling, joinpath(@__DIR__, "..", "equispaced_atoms_scaling.png"))
println("Plot saved: equispaced_atoms_scaling.png")
