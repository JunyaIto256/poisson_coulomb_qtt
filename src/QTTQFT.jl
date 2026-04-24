module QTTQFT

using FFTW
using QuadGK
using Interpolations

import QuanticsGrids as QG
import TensorCrossInterpolation as TCI
using QuanticsTCI: quanticscrossinterpolate, quanticsfouriermpo
import AlternatingCrossInterpolation as ACI

export coulomb_qtt_pipeline, fft_solve, direct_integrate, precompute_kernel, KernelCache

"""
    CoulombParams(; R, L, epsilon, tol, tci_maxiter, tci_nsearchglobalpivot)

QTT クーロン積分の計算パラメータ。
"""
Base.@kwdef struct CoulombParams
    R::Int = 20
    L::Float64 = 60.0
    epsilon::Float64 = 0.1
    tol::Float64 = 1e-8
    tci_maxiter::Int = 100
    tci_nsearchglobalpivot::Int = 20
end

"""
    CoulombResult

QTT クーロン積分パイプラインの計算結果。
"""
struct CoulombResult
    tt_V::TCI.TensorTrain
    igrid::QG.InherentDiscreteGrid{1}
    params::CoulombParams
    ranks::Dict{Symbol,Vector{Int}}
    timings::Dict{Symbol,Float64}
end

function idx_to_x(m, L, dx)
    return -L / 2 + (m + 0.5) * dx
end

"""
    KernelCache

`phi`, `psi` に依存しない共有データのキャッシュ。
- `tt_K`        : クーロンカーネル K(x) の QTT
- `tt_K_hat`    : K の QFT
- `fouriertt`   : 順方向 QFT の MPO
- `afouriertt`  : 逆方向 QFT の MPO
- `igrid`       : 量子数グリッド
- `K_rank`      : K の TCI ランク列
- `timings`     : キャッシュ構築の計時
"""
struct KernelCache
    tt_K::TCI.TensorTrain
    tt_K_hat::TCI.TensorTrain
    fouriertt::Any
    afouriertt::Any
    igrid::QG.InherentDiscreteGrid{1}
    K_rank::Vector{Int}
    params::CoulombParams
    timings::Dict{Symbol,Float64}
end

"""
    precompute_kernel(params::CoulombParams) -> KernelCache

`phi`, `psi` に依存しない K, K̂, QFT MPO を事前計算する。
複数回パイプラインを回す際に使い回せる。
"""
function precompute_kernel(params::CoulombParams)
    (; R, L, epsilon, tol, tci_maxiter, tci_nsearchglobalpivot) = params
    N = 2^R
    dx = L / N

    tci_opts = (;
        tolerance=tol,
        maxiter=tci_maxiter,
        nsearchglobalpivot=tci_nsearchglobalpivot,
    )
    igrid = QG.InherentDiscreteGrid{1}(R, 0)
    timings = Dict{Symbol,Float64}()

    local tt_K, K_rank
    timings[:K_tci] = @elapsed begin
        K_indexed(m) = begin
            d = m < N ÷ 2 ? m * dx : (m - N) * dx
            1.0 / sqrt(d^2 + epsilon^2)
        end
        qtt_K, K_rank, _ = quanticscrossinterpolate(
            Float64, K_indexed, igrid; nrandominitpivot=20, tci_opts...)
        tt_K = TCI.TensorTrain(qtt_K.tci)
    end

    local fouriertt, afouriertt
    timings[:qft_mpo] = @elapsed begin
        fouriertt = quanticsfouriermpo(R; sign=1.0, normalize=true)
        afouriertt = quanticsfouriermpo(R; sign=-1.0, normalize=true)
    end

    local tt_K_hat
    timings[:K_hat] = @elapsed begin
        tt_K_hat = TCI.contract(fouriertt, tt_K; algorithm=:naive, tolerance=tol)
        tt_K_hat *= 1 / sqrt(N)
    end

    timings[:total] = timings[:K_tci] + timings[:qft_mpo] + timings[:K_hat]

    return KernelCache(tt_K, tt_K_hat, fouriertt, afouriertt, igrid,
        K_rank, params, timings)
end

"""
    coulomb_qtt_pipeline(phi_func, psi_func, params::CoulombParams; kernel_cache=nothing)

QTT パイプラインでクーロンポテンシャル V(x) = ∫ phi(x')psi(x') / |x - x'|_ε dx' を計算する。

`kernel_cache::KernelCache` を渡すと K, K̂, QFT MPO の事前計算結果を再利用する
(同じ `params` で複数回実行する場合の高速化)。

返り値: `CoulombResult`
"""
function coulomb_qtt_pipeline(phi_func, psi_func, params::CoulombParams;
    kernel_cache::Union{KernelCache,Nothing}=nothing)
    (; R, L, epsilon, tol, tci_maxiter, tci_nsearchglobalpivot) = params
    N = 2^R
    dx = L / N

    tci_opts = (;
        tolerance=tol,
        maxiter=tci_maxiter,
        nsearchglobalpivot=tci_nsearchglobalpivot,
    )
    # ACI は自身の tolerance を TCI より 10 倍絞ることで TCI 相当の精度を実現する。
    # (同じ tol では ACI の局所最適化が TCI の大域的 pivoting より緩いため)
    aci_trunc = ACI.TruncationParameters(; tolerance=tol * 0.1)

    igrid = kernel_cache === nothing ? QG.InherentDiscreteGrid{1}(R, 0) : kernel_cache.igrid
    ranks = Dict{Symbol,Vector{Int}}()
    timings = Dict{Symbol,Float64}()

    # Step 1: phi, psi の QTT
    timings[:step1] = @elapsed begin
        qtt_phi, ranks[:phi], _ = quanticscrossinterpolate(
            Float64, m -> phi_func(idx_to_x(m, L, dx)), igrid; nrandominitpivot=20, tci_opts...)
        qtt_psi, ranks[:psi], _ = quanticscrossinterpolate(
            Float64, m -> psi_func(idx_to_x(m, L, dx)), igrid; nrandominitpivot=20, tci_opts...)
        tt_phi = TCI.TensorTrain(qtt_phi.tci)
        tt_psi = TCI.TensorTrain(qtt_psi.tci)
    end

    # Step 2: rho = phi * psi の QTT (Hadamard積 via ACI)
    timings[:step2] = @elapsed begin
        tt_rho, ranks[:rho], _ = ACI.elementwise(
            *, [tt_phi, tt_psi]; truncationparameters=aci_trunc, initial_guess=tt_phi)
    end

    # Step 3: K の QTT (cache があれば再利用)
    local tt_K
    if kernel_cache === nothing
        timings[:step3] = @elapsed begin
            K_indexed(m) = begin
                d = m < N ÷ 2 ? m * dx : (m - N) * dx
                1.0 / sqrt(d^2 + epsilon^2)
            end
            qtt_K, ranks[:K], _ = quanticscrossinterpolate(
                Float64, K_indexed, igrid; nrandominitpivot=20, tci_opts...)
            tt_K = TCI.TensorTrain(qtt_K.tci)
        end
    else
        tt_K = kernel_cache.tt_K
        ranks[:K] = kernel_cache.K_rank
        timings[:step3] = 0.0
    end

    # Step 4: QFT で rho, K をフーリエ変換 (K̂ と fouriertt は cache があれば再利用)
    local tt_rho_hat, tt_K_hat, fouriertt, afouriertt
    if kernel_cache === nothing
        timings[:step4] = @elapsed begin
            fouriertt = quanticsfouriermpo(R; sign=1.0, normalize=true)
            afouriertt = quanticsfouriermpo(R; sign=-1.0, normalize=true)
            tt_rho_hat = TCI.contract(fouriertt, tt_rho; algorithm=:naive, tolerance=tol)
            tt_rho_hat *= 1 / sqrt(N)
            tt_K_hat = TCI.contract(fouriertt, tt_K; algorithm=:naive, tolerance=tol)
            tt_K_hat *= 1 / sqrt(N)
        end
    else
        fouriertt = kernel_cache.fouriertt
        afouriertt = kernel_cache.afouriertt
        tt_K_hat = kernel_cache.tt_K_hat
        timings[:step4] = @elapsed begin
            tt_rho_hat = TCI.contract(fouriertt, tt_rho; algorithm=:naive, tolerance=tol)
            tt_rho_hat *= 1 / sqrt(N)
        end
    end

    # Step 5: V_hat = rho_hat * K_hat (Hadamard積 via TCI再補間; ComplexF64)
    timings[:step5] = @elapsed begin
        V_hat_from_tt(m) = begin
            q = QG.origcoord_to_quantics(igrid, m)
            tt_rho_hat(q) * tt_K_hat(q) * N * dx
        end
        qtt_V_hat, ranks[:V_hat], _ = quanticscrossinterpolate(
            ComplexF64, V_hat_from_tt, igrid; nrandominitpivot=20, tci_opts...)
        tt_V_hat = TCI.TensorTrain(qtt_V_hat.tci)
    end

    # Step 6: 逆 QFT で V(x) を得る
    timings[:step6] = @elapsed begin
        tt_V = TCI.contract(reverse(afouriertt), tt_V_hat; algorithm=:naive, tolerance=tol)
        tt_V *= sqrt(N)
    end

    timings[:total] = sum(timings[k] for k in [:step1, :step2, :step3, :step4, :step5, :step6])

    return CoulombResult(tt_V, igrid, params, ranks, timings)
end

"""
    evaluate(result::CoulombResult, x_points::AbstractVector)

CoulombResult から指定した座標での V(x) を評価する。
"""
function evaluate(result::CoulombResult, x_points::AbstractVector)
    (; R, L) = result.params
    N = 2^R
    dx = L / N
    V_vals = Float64[]
    for xv in x_points
        m = clamp(round(Int, (xv + L / 2) / dx - 0.5), 0, N - 1)
        q = QG.origcoord_to_quantics(result.igrid, m)
        push!(V_vals, real(result.tt_V(q)))
    end
    return V_vals
end

"""
    direct_integrate(phi_func, psi_func, x_points; epsilon=0.1)

数値積分による参照解の計算。
"""
function direct_integrate(phi_func, psi_func, x_points; epsilon=0.1)
    function V_direct(r)
        integrand(rp) = phi_func(rp) * psi_func(rp) / sqrt((r - rp)^2 + epsilon^2)
        val, _ = quadgk(integrand, -30.0, 30.0, rtol=1e-12)
        return val
    end
    return V_direct.(x_points)
end

"""
    fft_solve(phi_func, psi_func, x_sample; N_fft=2048, L=60.0, epsilon=0.1)

FFT による畳み込み（zero-padding 線形畳み込み）で参照解を計算する。
"""
function fft_solve(phi_func, psi_func, x_sample; N_fft=2048, L=60.0, epsilon=0.1)
    dx_f = L / N_fft
    x_f = [(-L / 2 + (n - 1) * dx_f) for n in 1:N_fft]
    rho_f = phi_func.(x_f) .* psi_func.(x_f)
    K_pad = zeros(2N_fft)
    for n in 0:N_fft-1
        K_pad[n+1] = 1.0 / sqrt((n * dx_f)^2 + epsilon^2)
    end
    for n in 1:N_fft
        K_pad[2N_fft-n+1] = 1.0 / sqrt((n * dx_f)^2 + epsilon^2)
    end
    rho_pad = zeros(2N_fft)
    rho_pad[1:N_fft] .= rho_f
    V_full = real.(ifft(fft(K_pad) .* fft(rho_pad))) .* dx_f
    V_vals = V_full[1:N_fft]
    itp = linear_interpolation(x_f, V_vals)
    return itp.(x_sample)
end

"""
    max_rank(result::CoulombResult)

全ステップの最大ランクを返す。
"""
function max_rank(result::CoulombResult)
    return maximum(maximum(v) for v in values(result.ranks))
end

"""
    n_params(result::CoulombResult)

QTT パラメータ数の概算を返す。
"""
function n_params(result::CoulombResult)
    return result.params.R * max_rank(result)^2
end

end # module QTTQFT
