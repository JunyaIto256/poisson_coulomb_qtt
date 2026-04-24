using Test
using QTTQFT

@testset "QTTQFT.jl" begin
    alpha1 = 1.0
    alpha2 = 0.8
    x1 = -0.5
    x2 = 0.5

    phi(r) = (2alpha1 / π)^(1 / 4) * exp(-alpha1 * (r - x1)^2)
    psi(r) = (2alpha2 / π)^(1 / 4) * exp(-alpha2 * (r - x2)^2)

    params = QTTQFT.CoulombParams(R=10, L=60.0, epsilon=0.1, tol=1e-6)

    @testset "CoulombParams" begin
        p_default = QTTQFT.CoulombParams()
        @test p_default.R == 20
        @test p_default.L == 60.0
        @test p_default.epsilon == 0.1
        @test p_default.tol == 1e-8
        @test p_default.tci_maxiter == 100
        @test p_default.tci_nsearchglobalpivot == 20

        p_custom = QTTQFT.CoulombParams(R=8, L=30.0, epsilon=0.5, tol=1e-4)
        @test p_custom.R == 8
        @test p_custom.L == 30.0
        @test p_custom.epsilon == 0.5
        @test p_custom.tol == 1e-4
    end

    @testset "idx_to_x" begin
        L = 10.0
        N = 4
        dx = L / N
        @test QTTQFT.idx_to_x(0, L, dx) ≈ -L / 2 + 0.5 * dx
        @test QTTQFT.idx_to_x(N - 1, L, dx) ≈ L / 2 - 0.5 * dx
        @test QTTQFT.idx_to_x(N ÷ 2, L, dx) ≈ 0.5 * dx
    end

    @testset "coulomb_qtt_pipeline" begin
        result = coulomb_qtt_pipeline(phi, psi, params)
        @test result isa QTTQFT.CoulombResult
        @test result.params === params
        @test haskey(result.timings, :total)
        @test all(haskey(result.timings, k) for k in [:step1, :step2, :step3, :step4, :step5, :step6])
        @test all(result.timings[k] >= 0 for k in [:step1, :step2, :step3, :step4, :step5, :step6])
        @test result.timings[:total] ≈ sum(result.timings[k] for k in [:step1, :step2, :step3, :step4, :step5, :step6])
        @test QTTQFT.max_rank(result) > 0
        @test all(haskey(result.ranks, k) for k in [:phi, :psi, :rho, :K, :V_hat])
    end

    @testset "n_params and max_rank" begin
        result = coulomb_qtt_pipeline(phi, psi, params)
        mr = QTTQFT.max_rank(result)
        np = QTTQFT.n_params(result)
        @test np == params.R * mr^2
        @test mr >= 1
        @test np >= params.R
    end

    @testset "evaluate and compare with direct" begin
        result = coulomb_qtt_pipeline(phi, psi, params)
        x_sample = collect(range(-4.0, stop=4.0, length=50))
        V_qtt = QTTQFT.evaluate(result, x_sample)
        V_ref = direct_integrate(phi, psi, x_sample; epsilon=params.epsilon)

        @test length(V_qtt) == length(x_sample)
        rel_err = maximum(abs.(V_qtt .- V_ref)) / maximum(abs.(V_ref))
        @test rel_err < 0.03  # R=10, tol=1e-6 での実際の精度は ~2%
    end

    @testset "evaluate boundary clamping" begin
        result = coulomb_qtt_pipeline(phi, psi, params)
        V_boundary = QTTQFT.evaluate(result, [-1000.0, 1000.0])
        @test length(V_boundary) == 2
        @test all(isfinite, V_boundary)
    end

    @testset "symmetry: phi == psi centered at origin" begin
        g(r) = (2 / π)^(1 / 4) * exp(-r^2)
        p_sym = QTTQFT.CoulombParams(R=10, L=60.0, epsilon=0.1, tol=1e-6)
        result = coulomb_qtt_pipeline(g, g, p_sym)
        xs = collect(range(0.5, stop=4.0, length=20))
        V_pos = QTTQFT.evaluate(result, xs)
        V_neg = QTTQFT.evaluate(result, -xs)
        @test maximum(abs.(V_pos .- V_neg)) / maximum(abs.(V_pos)) < 0.01
    end

    @testset "fft_solve" begin
        x_sample = collect(range(-4.0, stop=4.0, length=50))
        V_fft = fft_solve(phi, psi, x_sample; N_fft=1024, L=60.0, epsilon=0.1)
        V_ref = direct_integrate(phi, psi, x_sample; epsilon=0.1)

        @test length(V_fft) == length(x_sample)
        rel_err = maximum(abs.(V_fft .- V_ref)) / maximum(abs.(V_ref))
        @test rel_err < 0.05
    end

    @testset "fft_solve convergence" begin
        x_sample = collect(range(-4.0, stop=4.0, length=30))
        V_ref = direct_integrate(phi, psi, x_sample; epsilon=0.1)
        V_ref_max = maximum(abs.(V_ref))

        err_512 = maximum(abs.(fft_solve(phi, psi, x_sample; N_fft=512) .- V_ref)) / V_ref_max
        err_2048 = maximum(abs.(fft_solve(phi, psi, x_sample; N_fft=2048) .- V_ref)) / V_ref_max
        @test err_2048 < err_512
    end

    @testset "direct_integrate known properties" begin
        g(r) = exp(-r^2)
        x_pts = [0.0]
        V0 = direct_integrate(g, g, x_pts; epsilon=0.1)
        @test length(V0) == 1
        @test V0[1] > 0
        @test isfinite(V0[1])

        V_sym = direct_integrate(g, g, [2.0, -2.0]; epsilon=0.1)
        @test V_sym[1] ≈ V_sym[2] atol=1e-10
    end
end
