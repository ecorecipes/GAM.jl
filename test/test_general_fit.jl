@testset "General Fit (WPS Algorithm)" begin
    using Random, DataFrames, Statistics, Distributions

    Random.seed!(42)
    n = 200
    x = range(0, 2π; length = n)

    @testset "Gaussian: general matches PIRLS" begin
        Random.seed!(42)
        y = sin.(collect(x)) .+ 0.3 .* randn(n)
        df = DataFrame(x = collect(x), y = y)
        m_pirls = gam(@formula(y ~ s(x)), df)
        m_general = gam(@formula(y ~ s(x)), df; optimizer = :general)

        # Score-based EFS convergence stops the two optimizers at slightly
        # different points on the (flat) REML ridge, so agreement is no longer
        # at solver precision.
        # 1e-10 was inconsistent with every other family's tolerance in this
        # file (Poisson/Gamma use 1e-5, Binomial 1e-8) for the same
        # PIRLS-vs-general-optimizer comparison, and was tight enough to be
        # sensitive to platform-specific BLAS/LAPACK rounding (~6.4e-9
        # observed on Windows CI while passing comfortably elsewhere).
        # Measured directly: the two optimizers stop at log sp differing by
        # 6.7e-5, but their REML scores differ by only 7.4e-9 — the ridge is
        # flat to ~1e-9 across that range, so both are AT the optimum and the
        # gap is convergence tolerance, not a divergence. Gaussian now sits at
        # 2.6e-6 (fitted) / 4.3e-6 (deviance) after this session's TPRS basis
        # change, so it uses the same 1e-5 as Poisson/Gamma below for the same
        # PIRLS-vs-general comparison. `scale` still agrees to 7.6e-9.
        @test maximum(abs.(m_pirls.fitted_values .- m_general.fitted_values)) < 1.0e-5
        @test abs(m_pirls.deviance_val - m_general.deviance_val) < 1.0e-5
        @test abs(m_pirls.scale - m_general.scale) < 1.0e-6
    end

    @testset "Poisson: general matches PIRLS" begin
        Random.seed!(43)
        mu_true = exp.(0.5 .* sin.(collect(x)))
        y_pois = Float64.([rand(Poisson(m)) for m in mu_true])
        df = DataFrame(x = collect(x), y = y_pois)
        m_pirls = gam(@formula(y ~ s(x)), df; family = Poisson(), link = LogLink())
        m_general = gam(
            @formula(y ~ s(x)), df; family = Poisson(), link = LogLink(),
            optimizer = :general
        )

        @test maximum(abs.(m_pirls.fitted_values .- m_general.fitted_values)) < 5.0e-3
        @test abs(m_pirls.deviance_val - m_general.deviance_val) < 5.0e-2
    end

    @testset "Binomial: general matches PIRLS" begin
        Random.seed!(44)
        p_true = 1.0 ./ (1.0 .+ exp.(-2.0 .* sin.(collect(x))))
        y_bin = Float64.([rand() < p for p in p_true])
        df = DataFrame(x = collect(x), y = y_bin)
        m_pirls = gam(@formula(y ~ s(x)), df; family = Bernoulli(), link = LogitLink())
        m_general = gam(
            @formula(y ~ s(x)), df; family = Bernoulli(), link = LogitLink(),
            optimizer = :general
        )

        @test maximum(abs.(m_pirls.fitted_values .- m_general.fitted_values)) < 5.0e-4
        @test abs(m_pirls.deviance_val - m_general.deviance_val) < 1.0e-2
    end

    @testset "Gamma: general matches PIRLS" begin
        Random.seed!(45)
        mu_gam = 1.0 ./ (0.5 .+ abs.(sin.(collect(x))))
        y_gamma = [rand(Gamma(5.0, m / 5.0)) for m in mu_gam]
        df = DataFrame(x = collect(x), y = y_gamma)
        m_pirls = gam(@formula(y ~ s(x)), df; family = Gamma(), link = InverseLink())
        m_general = gam(
            @formula(y ~ s(x)), df; family = Gamma(), link = InverseLink(),
            optimizer = :general
        )

        @test maximum(abs.(m_pirls.fitted_values .- m_general.fitted_values)) < 1.0e-4
        @test abs(m_pirls.deviance_val - m_general.deviance_val) < 1.0e-3
    end

    @testset "ForwardDiff fallback for non-canonical link" begin
        # Gamma with LogLink (non-canonical) — exercises ForwardDiff path
        # PIRLS uses expected info, Newton uses observed info → slightly different sp
        Random.seed!(123)
        mu_gam = exp.(0.5 .* sin.(collect(x)))
        y_gamma = [rand(Gamma(5.0, m / 5.0)) for m in mu_gam]
        df = DataFrame(x = collect(x), y = y_gamma)

        m_pirls = gam(@formula(y ~ s(x)), df; family = Gamma(), link = LogLink())
        m_general = gam(
            @formula(y ~ s(x)), df; family = Gamma(), link = LogLink(),
            optimizer = :general
        )

        @test maximum(abs.(m_pirls.fitted_values .- m_general.fitted_values)) < 0.5
        @test cor(m_pirls.fitted_values, m_general.fitted_values) > 0.99
    end

    @testset "Invalid optimizer argument" begin
        df = DataFrame(x = collect(x), y = sin.(collect(x)))
        @test_throws ArgumentError gam(@formula(y ~ s(x)), df; optimizer = :invalid)
    end

    @testset "Distributions.logpdf derivatives consistency" begin
        # Verify ForwardDiff through Distributions.logpdf gives correct derivatives
        # This validates the core mechanism of the general fit method
        using ForwardDiff, GLM

        Random.seed!(99)
        test_cases = [
            (Normal(), IdentityLink(), 1.5, 0.8),
            (Poisson(), LogLink(), 3.0, 1.2),
            (Bernoulli(), LogitLink(), 1.0, 0.5),
            (Gamma(), InverseLink(), 2.0, 0.4),
        ]

        for (fam, lnk, y_val, eta_val) in test_cases
            # Helper that builds ℓ(η) = logpdf(D(linkinv(η)), y)
            ll_fn = let f = fam, l = lnk, yv = y_val
                η -> logpdf(GAM._make_distribution(f, GLM.linkinv(l, η)), yv)
            end

            dl_fd = ForwardDiff.derivative(ll_fn, eta_val)
            d2l_fd = ForwardDiff.derivative(
                η -> ForwardDiff.derivative(ll_fn, η), eta_val
            )

            h = 1.0e-5
            dl_num = (ll_fn(eta_val + h) - ll_fn(eta_val - h)) / (2h)
            d2l_num = (ll_fn(eta_val + h) - 2 * ll_fn(eta_val) + ll_fn(eta_val - h)) / h^2

            @test abs(dl_fd - dl_num) < 1.0e-5
            @test abs(d2l_fd - d2l_num) < 1.0e-3
        end
    end
end
