using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using Plots
using Random
using QTTQFT

#=
QTT (Quantics Tensor Train) を用いた1次元クーロン積分
全計算をQTT表現上で実施する版

手順:
  1. phi(x), psi(x) の QTT 表現を TCI で構成
  2. phi と psi の Hadamard 積で rho の QTT を構成（TCI再補間）
  3. K(x) の QTT 表現を TCI で構成（循環畳み込み配置）
  4. rho, K を quanticsfouriermpo で QFT → rho_hat, K_hat
  5. rho_hat と K_hat の Hadamard 積で V_hat を構成（TCI再補間）
  6. V_hat を逆 QFT して V(x) を得る
  7. FFT 解・直接積分と比較
=#

ENV["GKSwstype"] = "100"
Random.seed!(42)

# ========== パラメータ ==========
params = QTTQFT.CoulombParams(R=20, L=60.0, epsilon=0.1, tol=1e-8)
N_qtt = 2^params.R

println("=== QTT Coulomb integral (full QTT pipeline) ===")
println("R = $(params.R), N = $N_qtt, L = $(params.L), eps = $(params.epsilon)")

# ========== テスト用軌道 ==========
alpha1 = 1.0
alpha2 = 0.8
x1 = -0.5
x2 = 0.5

phi_func(r) = (2alpha1 / π)^(1 / 4) * exp(-alpha1 * (r - x1)^2)
psi_func(r) = (2alpha2 / π)^(1 / 4) * exp(-alpha2 * (r - x2)^2)

# ========== QTT パイプライン実行 ==========
println("\nRunning QTT pipeline ...")
result = coulomb_qtt_pipeline(phi_func, psi_func, params)

for (step, label) in [
    (:step1, "TCI: phi, psi"),
    (:step2, "Hadamard: rho"),
    (:step3, "TCI: K"),
    (:step4, "QFT: rho, K"),
    (:step5, "Hadamard: V_hat"),
    (:step6, "IQFT: V"),
]
    println("  Step ($label): $(round(result.timings[step], digits=3)) s")
end
println("  Total: $(round(result.timings[:total], digits=3)) s")

# ========== 結果の評価 ==========
println("\n[Evaluation] Comparing with reference ...")

x_sample = range(-8.0, stop=8.0, length=300) |> collect

V_qtt_vals = QTTQFT.evaluate(result, x_sample)
V_ref = direct_integrate(phi_func, psi_func, x_sample; epsilon=params.epsilon)

mr = QTTQFT.max_rank(result)
np = QTTQFT.n_params(result)
println("  QTT parameters: ~$np (R=$(params.R), max rank=$mr)")

# FFT 解を複数のグリッド点数で計算
fft_grid_sizes = [512, 1024, 2048, 4096, 8192]
fft_results = Dict{Int,Vector{Float64}}()
fft_times = Dict{Int,Float64}()
for N_f in fft_grid_sizes
    t = @elapsed begin
        fft_results[N_f] = fft_solve(phi_func, psi_func, x_sample;
            N_fft=N_f, L=params.L, epsilon=params.epsilon)
    end
    fft_times[N_f] = t
end

err_qtt = abs.(V_qtt_vals .- V_ref)
V_ref_max = maximum(abs.(V_ref))

println("\n=== Results: memory efficiency comparison ===")
println("  Method          | Grid points | Params (memory) | Max rel error |   Time")
println("  ────────────────|─────────────|─────────────────|───────────────|──────────")
for N_f in fft_grid_sizes
    err_f = abs.(fft_results[N_f] .- V_ref)
    rel_f = round(maximum(err_f) / V_ref_max * 100, sigdigits=3)
    t_f = round(fft_times[N_f] * 1000, digits=2)
    marker = N_f <= np ? " ←" : ""
    println("  FFT (N=$(lpad(N_f,5))) | $(lpad(N_f, 11)) | $(lpad(N_f, 15)) | $(lpad(rel_f, 10))%  | $(lpad(t_f, 7)) ms$marker")
end
rel_qtt = round(maximum(err_qtt) / V_ref_max * 100, sigdigits=3)
t_qtt_ms = round(result.timings[:total] * 1000, digits=2)
println("  QTT (R=$(params.R))      | $(lpad(N_qtt, 11)) | $(lpad("~$np", 15)) | $(lpad(rel_qtt, 10))%  | $(lpad(t_qtt_ms, 7)) ms")
println()
println("  ← : FFT params ≤ QTT params ($np)")
println("  QTT は ~$(np) パラメータで 2^$(params.R) = $N_qtt 点相当の精度を実現")

println("\n=== QTT timing breakdown ===")
println("  Step 1 (TCI: phi, psi):    $(round(result.timings[:step1], digits=3)) s")
println("  Step 2 (Hadamard: rho):    $(round(result.timings[:step2], digits=3)) s")
println("  Step 3 (TCI: K):           $(round(result.timings[:step3], digits=3)) s")
println("  Step 4 (QFT: rho, K):      $(round(result.timings[:step4], digits=3)) s")
println("  Step 5 (Hadamard: V_hat):  $(round(result.timings[:step5], digits=3)) s")
println("  Step 6 (IQFT: V):          $(round(result.timings[:step6], digits=3)) s")
println("  Total:                     $(round(result.timings[:total], digits=3)) s")

# ========== プロット ==========
N_fft_compare = 2048
V_fft_compare = fft_results[N_fft_compare]
err_fft_compare = abs.(V_fft_compare .- V_ref)

p1 = plot(x_sample, V_qtt_vals, label="V(x) [QTT, ~$(np) params]", xlabel="x", ylabel="V(x)",
    title="Coulomb potential (same memory budget)", lw=2, color=:steelblue)
plot!(p1, x_sample, V_fft_compare, label="V(x) [FFT, N=$N_fft_compare]",
    ls=:dash, lw=2, color=:darkorange)
plot!(p1, x_sample, V_ref, label="V(x) [direct]", ls=:dot, lw=1, color=:red, alpha=0.6)

err_qtt_safe = max.(err_qtt, 1e-16)
err_fft_safe = max.(err_fft_compare, 1e-16)
p2 = plot(x_sample, err_qtt_safe, label="|error| QTT (~$(np) params)", xlabel="x", ylabel="|dV|",
    title="Absolute error (same memory budget)", lw=2, yscale=:log10, color=:steelblue)
plot!(p2, x_sample, err_fft_safe, label="|error| FFT (N=$N_fft_compare)",
    lw=2, ls=:dash, color=:darkorange)

p = plot(p1, p2, layout=(2, 1), size=(800, 700), margin=5Plots.mm)
savefig(p, joinpath(@__DIR__, "..", "poisson_coulomb_1d_qtt.png"))
println("\nPlot saved:     poisson_coulomb_1d_qtt.png")

println("\n=== QTT compression info ===")
for (k, v) in pairs(result.ranks)
    print("$k: $(maximum(v)) | ")
end
println()
println("Original grid: $N_qtt points → V stored as QTT with $(params.R) tensors (~$(np) params)")
