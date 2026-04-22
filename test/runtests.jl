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

    @testset "coulomb_qtt_pipeline" begin
        result = coulomb_qtt_pipeline(phi, psi, params)
        @test result isa QTTQFT.CoulombResult
        @test haskey(result.timings, :total)
        @test QTTQFT.max_rank(result) > 0
    end

    @testset "evaluate and compare with direct" begin
        result = coulomb_qtt_pipeline(phi, psi, params)
        x_sample = collect(range(-4.0, stop=4.0, length=50))
        V_qtt = QTTQFT.evaluate(result, x_sample)
        V_ref = direct_integrate(phi, psi, x_sample; epsilon=params.epsilon)

        rel_err = maximum(abs.(V_qtt .- V_ref)) / maximum(abs.(V_ref))
        @test rel_err < 0.01
    end

    @testset "fft_solve" begin
        x_sample = collect(range(-4.0, stop=4.0, length=50))
        V_fft = fft_solve(phi, psi, x_sample; N_fft=1024, L=60.0, epsilon=0.1)
        V_ref = direct_integrate(phi, psi, x_sample; epsilon=0.1)

        rel_err = maximum(abs.(V_fft .- V_ref)) / maximum(abs.(V_ref))
        @test rel_err < 0.05
    end
end
