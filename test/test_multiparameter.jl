# Tests for multi-parameter models (evgam: GEV and GPD)
using Test
using GAM
using GAM: nll_total, nll_derivs!, gev_nll_derivs_exact!, gpd_nll_derivs_exact!,
    deriv_ncols, hess_col, grad_col,
    assemble_gradient, assemble_hessian!,
    mp_newton_inner, mp_control, _compute_eta,
    build_penalty_matrices, count_sp,
    param_links, initial_eta
using LinearAlgebra
using Statistics
using Random
using StatsAPI: predict

@testset "Multi-parameter models" begin

    # ================================================================
    # GEV NLL correctness
    # ================================================================
    @testset "GEV NLL" begin
        fam = GEVFamily()
        # Known computation: y=3, μ=2, ψ=log(1)=0, ξ=0.2
        # σ = 1, t = 0.2*(3-2)/1 = 0.2, s = 1.2
        # NLL = 0 + (5+1)*log(1.2) + 1.2^(-5) = 6*0.1823 + 0.4019 = 1.4959
        y = [3.0]
        η = [Float64[2.0], Float64[0.0], Float64[0.2]]
        nll = nll_total(fam, y, η)
        expected = 0.0 + (1 / 0.2 + 1) * log(1.2) + 1.2^(-1 / 0.2)
        @test nll ≈ expected atol = 1.0e-10

        # Gumbel limit (ξ ≈ 0)
        η0 = [Float64[2.0], Float64[0.0], Float64[0.0]]
        nll0 = nll_total(fam, y, η0)
        expected0 = 0.0 + 1.0 + exp(-1.0)  # ψ + z + exp(-z), z = (3-2)/1 = 1
        @test nll0 ≈ expected0 atol = 1.0e-6
    end

    # ================================================================
    # GEV derivatives vs finite differences
    # ================================================================
    @testset "GEV derivatives" begin
        fam = GEVFamily()
        y = [3.5, 2.1, 4.0]
        μ = [2.0, 1.5, 3.0]
        ψ = [0.5, 0.2, -0.1]
        ξ = [0.2, -0.1, 0.05]

        out = zeros(3, 9)
        gev_nll_derivs_exact!(out, y, μ, ψ, ξ)

        # Check gradient via FD for each observation
        h = 1.0e-5
        for j in 1:3
            η_base = [Float64[μ[j]], Float64[ψ[j]], Float64[ξ[j]]]
            f0 = nll_total(fam, [y[j]], η_base)

            for k in 1:3
                η_p = deepcopy(η_base)
                η_p[k][1] += h
                fp = nll_total(fam, [y[j]], η_p)
                fd = (fp - f0) / h
                @test out[j, k] ≈ fd atol = 1.0e-4
            end
        end
    end

    # ================================================================
    # GPD NLL correctness
    # ================================================================
    @testset "GPD NLL" begin
        fam = GPDFamily()
        # y=1.5, ψ=0, ξ=0.2 → σ=1, t=0.3, s=1.3
        # NLL = 0 + (5+1)*log(1.3) = 6*0.2624 = 1.5745
        y = [1.5]
        η = [Float64[0.0], Float64[0.2]]
        nll = nll_total(fam, y, η)
        expected = 0.0 + (1 / 0.2 + 1) * log(1 + 0.2 * 1.5 / 1.0)
        @test nll ≈ expected atol = 1.0e-10

        # Exponential limit (ξ ≈ 0): NLL = ψ + y/σ
        η0 = [Float64[0.0], Float64[0.0]]
        nll0 = nll_total(fam, y, η0)
        @test nll0 ≈ 0.0 + 1.5 atol = 1.0e-6
    end

    # ================================================================
    # GPD derivatives vs finite differences
    # ================================================================
    @testset "GPD derivatives" begin
        fam = GPDFamily()
        y = [1.5, 0.3, 2.0]
        ψ = [0.3, -0.2, 0.5]
        ξ = [0.15, 0.3, -0.1]

        out = zeros(3, 5)
        gpd_nll_derivs_exact!(out, y, ψ, ξ)

        h = 1.0e-5
        for j in 1:3
            η_base = [Float64[ψ[j]], Float64[ξ[j]]]
            f0 = nll_total(fam, [y[j]], η_base)

            for k in 1:2
                η_p = deepcopy(η_base)
                η_p[k][1] += h
                fp = nll_total(fam, [y[j]], η_p)
                fd = (fp - f0) / h
                @test out[j, k] ≈ fd atol = 1.0e-4
            end
        end
    end

    # ================================================================
    # Derivative column indexing
    # ================================================================
    @testset "Derivative indexing" begin
        # K=3: 3 grad + 6 Hessian = 9 columns
        @test deriv_ncols(3) == 9
        @test deriv_ncols(2) == 5
        @test deriv_ncols(1) == 2

        # Hessian column indices for K=3
        @test hess_col(3, 1, 1) == 4  # (1,1)
        @test hess_col(3, 1, 2) == 5  # (1,2)
        @test hess_col(3, 2, 2) == 6  # (2,2)
        @test hess_col(3, 1, 3) == 7  # (1,3)
        @test hess_col(3, 2, 3) == 8  # (2,3)
        @test hess_col(3, 3, 3) == 9  # (3,3)
    end

    # ================================================================
    # Gradient/Hessian assembly
    # ================================================================
    @testset "Assembly" begin
        n = 50
        K = 2
        p1, p2 = 3, 2
        p = p1 + p2

        X1 = randn(n, p1)
        X2 = randn(n, p2)
        X_list = Matrix{Float64}[X1, X2]

        # Create synthetic per-obs derivatives
        derivs = randn(n, deriv_ncols(K))

        g = assemble_gradient(derivs, X_list)
        @test length(g) == p
        @test g[1:p1] ≈ X1' * derivs[:, 1]
        @test g[(p1 + 1):p] ≈ X2' * derivs[:, 2]

        H = zeros(p, p)
        assemble_hessian!(H, derivs, X_list)
        @test size(H) == (p, p)
        @test H ≈ H'  # symmetric
        # Check block (1,1): X1' * diag(derivs[:,3]) * X1
        @test H[1:p1, 1:p1] ≈ X1' * Diagonal(derivs[:, hess_col(2, 1, 1)]) * X1
        # Check block (1,2): X1' * diag(derivs[:,4]) * X2
        @test H[1:p1, (p1 + 1):p] ≈ X1' * Diagonal(derivs[:, hess_col(2, 1, 2)]) * X2
    end

    # ================================================================
    # Inner Newton convergence
    # ================================================================
    @testset "Inner Newton" begin
        Random.seed!(123)
        fam = GPDFamily()
        n = 200
        # Generate proper GPD data (positive exceedances)
        y = Float64[]
        for _ in 1:n
            u = rand()
            push!(y, 1.0 * ((1 - u)^(-0.1) - 1) / 0.1)  # GPD(σ=1, ξ=0.1)
        end

        X1 = hcat(ones(n), randn(n))  # log-scale: intercept + covariate
        X2 = ones(n, 1)                # shape: intercept only
        X_list = Matrix{Float64}[X1, X2]
        p = 3
        β = zeros(p)
        S = zeros(p, p)
        ctrl = mp_control(inner_tol = 1.0e-6, inner_maxit = 200)

        β_opt, nll, g, H, conv = mp_newton_inner(fam, y, X_list, β, S, ctrl)
        @test conv
        @test maximum(abs, g) < 1.0e-2  # gradient near zero (exact depends on Hessian conditioning)
        @test isfinite(nll)
    end

    # ================================================================
    # Full evgam fit — GEV
    # ================================================================
    @testset "evgam GEV fit" begin
        Random.seed!(42)
        n = 200
        x = range(0, 3, length = n)
        μ_true = 2.0 .+ 0.5 .* sin.(2π .* x)

        y = similar(x, Float64)
        for i in 1:n
            u = rand()
            yp = -log(u)
            y[i] = μ_true[i] + 0.5 * (yp^(-0.1) - 1) / 0.1
        end

        df = (; y = collect(y), x = collect(x))

        m = evgam(
            [
                @formulak(y ~ s(x, bs = :cr, k = 8)),
                @formulak(y ~ 1),
                @formulak(y ~ 1),
            ],
            df, GEVFamily()
        )

        @test m.converged
        @test m.nobs == n
        @test nparams(m) == 3
        @test length(m.coefficients) > 3
        # Location intercept should be near 2.0
        @test abs(m.coefficients[1] - 2.0) < 0.5
        # Shape should be near 0.1
        @test abs(param_coef(m, 3)[1] - 0.1) < 0.15
    end

    # ================================================================
    # Full evgam fit — GPD
    # ================================================================
    @testset "evgam GPD fit" begin
        Random.seed!(99)
        n = 300
        y = similar(Vector{Float64}, n)
        for i in 1:n
            u = rand()
            y[i] = 1.0 * ((1 - u)^(-0.1) - 1) / 0.1  # GPD(σ=1, ξ=0.1)
        end

        df = (; y = y)

        m = evgam(
            [
                @formulak(y ~ 1),
                @formulak(y ~ 1),
            ],
            df, GPDFamily()
        )

        @test m.converged
        @test nparams(m) == 2
        # Log-scale should be near log(1) = 0
        @test abs(param_coef(m, 1)[1]) < 0.5
        # Shape should be near 0.1
        @test abs(param_coef(m, 2)[1] - 0.1) < 0.15
    end

    # ================================================================
    # Modularity: family interface
    # ================================================================
    @testset "Family interface" begin
        gev = GEVFamily()
        gpd = GPDFamily()

        @test nparams(gev) == 3
        @test nparams(gpd) == 2
        @test param_names(gev) == ["location", "logscale", "shape"]
        @test param_names(gpd) == ["logscale", "shape"]
        @test param_links(gev) == [:identity, :log, :identity]
        @test param_links(gpd) == [:log, :identity]

        # initial_eta
        y = [1.0, 2.0, 3.0]
        η_gev = initial_eta(gev, y)
        @test length(η_gev) == 3
        @test all(length(η) == 3 for η in η_gev)

        η_gpd = initial_eta(gpd, y)
        @test length(η_gpd) == 2
        @test all(length(η) == 3 for η in η_gpd)
    end
    @testset "Penalty rank is independent of smoothing parameters" begin
        Sl = [diagm([0.0, 1.0, 0.0]), diagm([0.0, 0.0, 1.0])]
        @test GAM._penalty_null_dim(Sl, 3) == 1
        for lsp in (
                [-30.0, -30.0], [-30.0, 30.0], [30.0, -30.0],
                [30.0, 30.0], log.([1.0e12, 1.0e-3]),
            )
            # Exact diagonal oracle; measured error 0. Allow 1e-12 for
            # floating-point log/factorization roundoff across platforms.
            @test GAM._logdet_penalty(Sl, lsp, 3) ≈ sum(lsp) atol = 1.0e-12 rtol = 0
        end

        # The old relative cutoff dropped the eigenvalue 100 as lambda
        # crossed 1e12, making log|S| fall by log(100) instead of increasing.
        lp = log.([1.0e12 * (1 - 1.0e-5), 100.0])
        lq = log.([1.0e12 * (1 + 1.0e-5), 100.0])
        dp = GAM._logdet_penalty(Sl, lp, 3)
        dq = GAM._logdet_penalty(Sl, lq, 3)
        @test dq > dp
        @test dq - dp ≈ sum(lq) - sum(lp) atol = 1.0e-12 rtol = 0

        scaled = [1.0e12 .* Sl[1], 1.0e-12 .* Sl[2]]
        @test GAM._penalty_null_dim(scaled, 3) == 1
        @test GAM._logdet_penalty(scaled, log.([1.0e-12, 1.0e12]), 3) ≈ 0.0 atol = 1.0e-12
        @test GAM._penalty_null_dim([zeros(3, 3)], 3) == 3
        @test GAM._logdet_penalty([zeros(3, 3)], [30.0], 3) == 0.0
        @test GAM._penalty_null_dim(Matrix{Float64}[], 3) == 3
        @test GAM._logdet_penalty(Matrix{Float64}[], Float64[], 3) == 0.0
    end

    @testset "Joint penalty derivatives also drive RS/CG EFS updates" begin
        Sl = [
            diagm([0.0, 1.0, 1.0, 0.0]), diagm([0.0, 0.0, 1.0, 0.0]),
            diagm([0.0, 0.0, 0.0, 1.0]),
        ]
        lsp = zeros(3)
        ld, derivs = GAM._mp_penalty_stats(Sl, lsp)
        # log|S| = rho1 + log(exp(rho1)+exp(rho2)) + rho3.
        # Exact diagonal oracle; 1e-12 allows factorization roundoff.
        @test ld ≈ log(2.0) atol = 1.0e-12 rtol = 0
        @test derivs ≈ [1.5, 0.5, 1.0] atol = 1.0e-12 rtol = 0
        GAM._efs_update_param!(
            lsp, Sl, [0.0, 1.0, 1.0],
            Matrix{Float64}(I, 3, 3), ones(3), diagm([0.0, 1.0, 2.0]),
            [0, 3, 4], 1
        )
        @test exp.(lsp) ≈ [1 / 3, 1 / 6, 1.0] atol = 1.0e-12 rtol = 0
        @test lsp[3] == 0.0  # the second distribution parameter is untouched
    end

    @testset "Overlapping tensor penalties: EFS vs mgcv" begin
        n = 225
        x = ((1:n) .- 0.5) ./ n
        z = mod.((1:n) .* sqrt(2.0), 1.0)
        y = sin.(2π .* x) .* cos.(2π .* z) .+ 0.2 .* sin.(29.0 .* (1:n))
        fs = [
            GAM.@formulak(y ~ te(x, z, k = 5, bs = [:cr, :cr])),
            GAM.@formulak(y ~ 1),
        ]
        m = gamlss(fs, (y = y, x = x, z = z), GaussianLS())
        Sl = build_penalty_matrices(m.smooths, m.param_offsets)
        p = length(m.coefficients)
        Mp = GAM._penalty_null_dim(Sl, p)
        @test sum(rank, Sl) == 30
        @test p - Mp == 21
        @test m.converged

        # mgcv 1.9-4, same data and formula:
        # gam(list(y~te(x,z,k=5,bs=c("cr","cr")),~1),
        #     family=gaulss(b=0), method="REML")
        # b=0 matches Julia's log(sigma) link exactly.
        mgcv_sp = [2.093066556504334, 7.643474615125003]
        mgcv_reml = -55.55831547561183
        # EFS vs outer Newton: measured score gap 1.53e-4 and max marginal
        # sp error 0.75%; allow about 6x and 4x headroom, respectively.
        # Individual ranks in the EFS numerator gave a 0.873 score gap.
        @test m.reml ≈ mgcv_reml atol = 1.0e-3 rtol = 0
        @test exp.(m.sp) ≈ mgcv_sp rtol = 0.03

        # Fixed-sp parity isolates the likelihood, basis and determinant
        # from optimization. Measured absolute error 1.42e-11; 1e-8 allows
        # headroom for the inner Newton solve and platform arithmetic.
        ref_score, _, _ = GAM.mp_reml(
            log.(mgcv_sp), m.family, y, m.X_list,
            Sl, copy(m.coefficients), m.param_offsets,
            mp_control(inner_tol = 1.0e-8, inner_maxit = 200); Mp = Mp
        )
        @test ref_score ≈ mgcv_reml atol = 1.0e-8 rtol = 0
    end

    @testset "Multi-parameter offsets" begin
        rng_off = Random.MersenneTwister(31)
        n = 300
        x = sort(rand(rng_off, n)) .* 2
        off = 0.5 .* sin.(4 .* x) .+ 2.0 .* x
        f_true = sin.(2π .* x)
        y = off .+ f_true .+ 0.2 .* randn(rng_off, n)
        df = (y = y, x = x)
        fs = [GAM.@formulak(y ~ s(x, k = 12, bs = :cr)), GAM.@formulak(y ~ 1)]

        @testset "shapes and validation" begin
            @test GAM._normalize_mp_offset(nothing, 2, n) === nothing
            @test GAM._normalize_mp_offset(0, 2, n) === nothing   # legacy scalar-0
            ol = GAM._normalize_mp_offset(off, 2, n)
            @test ol isa Vector{Vector{Float64}} && length(ol) == 2
            @test ol[1] == off && all(iszero, ol[2])
            ol2 = GAM._normalize_mp_offset([nothing, off], 2, n)
            @test all(iszero, ol2[1]) && ol2[2] == off
            @test_throws ArgumentError GAM._normalize_mp_offset(ones(7), 2, n)
            @test_throws ArgumentError GAM._normalize_mp_offset([off, off, off], 2, n)
            @test_throws ArgumentError GAM._normalize_mp_offset(1.5, 2, n)
        end

        @testset "location offset: recovery and equivalence" begin
            m_off = gamlss(fs, df, GaussianLS(); offset = off)
            m_ref = gamlss(fs, (y = y .- off, x = x), GaussianLS())
            # offset fit ≡ shifted-response fit (identity-link location)
            @test maximum(abs.(m_off.coefficients .- m_ref.coefficients)) < 1.0e-6
            @test cor(m_off.fitted_eta[1] .- off, f_true) > 0.99
            # a varying offset is NOT absorbable by the intercept
            m_no = gamlss(fs, df, GaussianLS())
            @test maximum(abs.(m_no.coefficients .- m_off.coefficients)) > 0.1
            # training predict includes the stored offset; newdata round-trips
            p_tr = predict(m_off)[:, 1]
            @test maximum(abs.(p_tr .- m_off.fitted_eta[1])) < 1.0e-10
            p_new = predict(m_off, df; offset = off)[:, 1]
            @test maximum(abs.(p_new .- p_tr)) < 1.0e-8
            @test m_off.offsets isa Vector{Vector{Float64}}
            @test m_no.offsets === nothing
        end

        @testset "per-parameter offset on the second LP" begin
            off2 = 0.5 .* x
            σv = exp.(-1.0 .+ off2)
            y2 = sin.(2π .* x) .+ σv .* randn(rng_off, n)
            m_s = gamlss(
                [
                    GAM.@formulak(y ~ s(x, k = 10, bs = :cr)),
                    GAM.@formulak(y ~ 1),
                ],
                (y = y2, x = x), GaussianLS(); offset = [nothing, off2]
            )
            resid2 = m_s.fitted_eta[2] .- off2
            @test std(resid2) < 1.0e-10           # η₂ − off₂ is the constant intercept
            @test abs(mean(resid2) - (-1.0)) < 0.3
        end

        @testset "RS/CG solvers with offset" begin
            m_rs = gamlss(fs, df, GaussianLS(); method = :rs, offset = off)
            m_cg = gamlss(fs, df, GaussianLS(); method = :cg, offset = off)
            @test cor(m_rs.fitted_eta[1] .- off, f_true) > 0.99
            @test cor(m_cg.fitted_eta[1] .- off, f_true) > 0.99
        end

        @testset "evgam GPD log-scale offset" begin
            rng_g = Random.MersenneTwister(33)
            n3 = 500
            x3 = rand(rng_g, n3)
            off3 = 1.0 .* x3
            ξt = 0.15
            σ3 = exp.(-0.5 .+ off3)
            u = rand(rng_g, n3)
            y3 = σ3 ./ ξt .* ((1 .- u) .^ (-ξt) .- 1.0)
            m_g = evgam(
                [GAM.@formulak(y ~ 1), GAM.@formulak(y ~ 1)],
                (y = y3, x = x3), GPDFamily(); offset = [off3, nothing]
            )
            @test abs(m_g.coefficients[1] - (-0.5)) < 0.3   # log-scale intercept
            @test abs(m_g.fitted_eta[2][1] - ξt) < 0.15     # shape
        end
    end
end
