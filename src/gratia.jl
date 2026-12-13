# ============================================================================
# Gratia-like diagnostics and visualization utilities for GAM.jl
#
# Ported from R's gratia package by Gavin Simpson.
# Provides: smooth evaluation on grids, derivatives, posterior simulation,
# model diagnostics, and data structures for plotting.
# ============================================================================

using Random: AbstractRNG, default_rng, MersenneTwister, randn!, randn, rand
using Distributions: MvNormal, quantile as dquantile, Normal as DNormal, Poisson as DPoisson,
    NegativeBinomial as DNegBin, cdf, pdf

# ============================================================================
# Result types — lightweight structs for tabular output
# ============================================================================

"""
    SmoothEstimates

Tabular result from [`smooth_estimates`](@ref). Contains evaluation grid,
estimated smooth values, and standard errors for one or more smooth terms.

# Fields
- `smooth`: smooth label per row (e.g. `"s(x)"`)
- `covariates`: `Dict{Symbol, Vector{Float64}}` of covariate grid values.
  Each vector has one entry per table ROW (aligned with `estimate`); rows
  belonging to smooths that do not use a given covariate hold `NaN`.
- `estimate`: estimated smooth effect f̂(x)
- `se`: pointwise standard error of the estimate
- `by_level`: for a factor-`by` smooth, the factor level the row belongs to;
  `nothing` for every other row. A factor-`by` term is really one curve per
  level, so the grid is repeated once per level and this column says which
  curve a row is on — mask by it before plotting, or the levels join up into
  one zig-zag.
"""
struct SmoothEstimates
    smooth::Vector{String}
    covariates::Dict{Symbol, Vector{Float64}}
    estimate::Vector{Float64}
    se::Vector{Float64}
    by_level::Vector{Union{String, Nothing}}
end

# Keep the 4-argument form working: `by_level` was appended, and every
# existing construction site and consumer predates it.
SmoothEstimates(smooth, covariates, estimate, se) =
    SmoothEstimates(
    smooth, covariates, estimate, se,
    Union{String, Nothing}[nothing for _ in eachindex(estimate)]
)

"""
    PartialResiduals

Tabular result from [`partial_residuals`](@ref), in long format: one row per
(smooth, observation). `smooth` is the smooth's label, `xname` the covariate
name, `x` the covariate value, and `residual` the partial residual
f̂ⱼ(xᵢ) + ε̂ᵢ (working residuals, link scale). Plots.jl recipes overlay the
residuals as scatter panels per smooth.
"""
struct PartialResiduals
    smooth::Vector{String}
    xname::Vector{String}
    x::Vector{Float64}
    residual::Vector{Float64}
end

"""
    DerivativeEstimates

Tabular result from [`derivatives`](@ref). Contains estimated derivatives of
smooth terms with confidence intervals.

# Fields
- `smooth`: smooth label per row
- `x`: covariate values at which derivatives are evaluated
- `derivative`: estimated derivative value
- `se`: standard error of derivative
- `lower`: lower confidence bound
- `upper`: upper confidence bound
- `order`: derivative order (1 or 2)
- `type`: difference type (:forward, :backward, or :central)
"""
struct DerivativeEstimates
    smooth::Vector{String}
    x::Vector{Float64}
    derivative::Vector{Float64}
    se::Vector{Float64}
    lower::Vector{Float64}
    upper::Vector{Float64}
    order::Int
    type::Symbol
end

"""
    AppraiseData

Diagnostic data from [`appraise`](@ref) for creating model checking plots.

# Fields
- `residuals_deviance`: deviance residuals
- `residuals_pearson`: Pearson residuals
- `linear_predictor`: η values
- `observed`: observed response y
- `fitted`: fitted values μ̂
- `qq_theoretical`: reference quantiles for the QQ plot (simulated envelope
  midpoints under `method = :simulate`, the default; theoretical N(0,1)
  quantiles under `method = :normal`)
- `qq_sample`: sorted standardized residuals of the requested `type`
  (deviance by default), divided by √scale
"""
struct AppraiseData
    residuals_deviance::Vector{Float64}
    residuals_pearson::Vector{Float64}
    linear_predictor::Vector{Float64}
    observed::Vector{Float64}
    fitted::Vector{Float64}
    qq_theoretical::Vector{Float64}
    qq_sample::Vector{Float64}
end

"""
    RootogramData

Data for rootogram visualization from [`rootogram`](@ref).

# Fields
- `count`: count values (0, 1, 2, …)
- `observed`: observed frequencies
- `expected`: expected frequencies from fitted model
- `sqrt_observed`: √(observed frequency)
- `sqrt_expected`: √(expected frequency)
"""
struct RootogramData
    count::Vector{Int}
    observed::Vector{Float64}
    expected::Vector{Float64}
    sqrt_observed::Vector{Float64}
    sqrt_expected::Vector{Float64}
end

"""
    OverviewTable

Summary table from [`overview`](@ref) listing all smooth terms and their properties.
"""
struct OverviewTable
    label::Vector{String}
    smooth_type::Vector{String}
    dimension::Vector{Int}
    basis_size::Vector{Int}
    edf::Vector{Float64}
    edf_ratio::Vector{Float64}
end

# ============================================================================
# smooth_estimates — evaluate smooth terms on a grid
# ============================================================================

"""
    smooth_estimates(m::GamModel; select=nothing, n=100, data=nothing,
                     unconditional=false, overall_uncertainty=true)

Evaluate estimated smooth terms on a grid of covariate values.

# Arguments
- `select`: indices or labels of smooths to evaluate (default: all)
- `n`: number of grid points per covariate
- `data`: custom evaluation data (NamedTuple or Tables-compatible); if nothing,
  an evenly-spaced grid over the covariate range is generated
- `unconditional`: use the smoothing-parameter-corrected covariance `Vc`
  (Wood, Pya & Säfken 2016) instead of `Vp`, widening the intervals to account
  for having estimated the smoothing parameters — mgcv's `unconditional = TRUE`.
  Warns and falls back to `Vp` for fits without it (see [`has_vc`](@ref))
- `overall_uncertainty`: include uncertainty in the intercept. `true`
  (default) corresponds to mgcv's `type="iterms"`, `false` to `type="terms"`.
  These target **different estimands**, so their intervals are not
  interchangeable: `true` describes the smooth plus the intercept's
  uncertainty, `false` the centred smooth alone. Both are correctly
  calibrated for what they estimate — in a 400-replicate Gaussian study,
  nominal-95% coverage of the true centred smooth was 0.976 with `true` and
  0.964 with `false` — so compare like with like when checking coverage.

# Returns
A [`SmoothEstimates`](@ref) struct.

# Example
```julia
m = gam(@formula(y ~ s(x, k = 10)), df)
se = smooth_estimates(m; n = 200)
se.estimate, se.se          # fitted smooth and pointwise SEs on the grid
```
"""
function smooth_estimates(
        m::GamModel;
        select = nothing,
        n::Int = 100,
        data = nothing,
        unconditional::Bool = false,
        overall_uncertainty::Bool = true,
    )
    smooth_indices = _resolve_smooth_select(m, select)

    all_labels = String[]
    all_estimates = Float64[]
    all_se = Float64[]
    all_by_levels = Union{String, Nothing}[]
    # per-smooth covariate values, assembled into row-aligned vectors below
    smooth_cov_vals = Vector{Tuple{Vector{Symbol}, Dict{Symbol, Vector{Float64}}, Int}}()

    Vcov = _covariance_for(m, unconditional)

    for si in smooth_indices
        sm = m.smooths[si]
        spec = sm.spec
        vars = spec.term_vars
        sm_idx = sm.first_para:sm.last_para
        beta_s = m.coefficients[sm_idx]

        if data === nothing
            eval_data = _make_smooth_grid(m, sm, n)
        else
            eval_data = Tables.columntable(data)
        end

        X_pred = predict_matrix(sm, eval_data)
        f_hat = X_pred * beta_s

        # Standard errors
        Vp_s = Vcov[sm_idx, sm_idx]
        if overall_uncertainty && _gam_has_intercept(m)
            # Include intercept uncertainty
            # Column count only — take it from the coefficient vector rather
            # than reassembling an n × p matrix to read one integer.
            p = length(m.coefficients)
            X_full = zeros(size(X_pred, 1), p)
            X_full[:, sm_idx] .= X_pred
            X_full[:, 1] .= 1.0  # intercept
            se_vec = sqrt.(max.(vec(sum((X_full * Vcov) .* X_full; dims = 2)), 0.0))
        else
            se_vec = sqrt.(max.(diag(X_pred * Vp_s * X_pred'), 0.0))
        end

        n_pts = length(f_hat)
        append!(all_labels, fill(spec.label, n_pts))
        append!(all_estimates, f_hat)
        append!(all_se, se_vec)

        cov_dict = Dict{Symbol, Vector{Float64}}()
        for v in vars
            cov_dict[v] = Float64.(collect(Tables.getcolumn(eval_data, v)))
        end
        push!(smooth_cov_vals, (collect(vars), cov_dict, n_pts))

        # Record which factor-`by` curve each row belongs to, so callers can
        # separate the per-level curves without re-deriving the layout.
        if spec.by !== nothing &&
                spec.by in Tables.columnnames(eval_data)
            bc = collect(Tables.getcolumn(eval_data, spec.by))
            if !(eltype(bc) <: Real)
                append!(
                    all_by_levels,
                    Union{String, Nothing}[string(b) for b in bc]
                )
            else
                append!(
                    all_by_levels,
                    Union{String, Nothing}[nothing for _ in 1:n_pts]
                )
            end
        else
            append!(
                all_by_levels,
                Union{String, Nothing}[nothing for _ in 1:n_pts]
            )
        end
    end

    # Assemble ROW-ALIGNED covariate vectors: one entry per table row, NaN
    # for rows whose smooth does not use that covariate (so masking by the
    # `smooth` column always lines up)
    n_total = length(all_estimates)
    all_covariates = Dict{Symbol, Vector{Float64}}()
    row0 = 0
    for (vars, cov_dict, n_pts) in smooth_cov_vals
        for v in vars
            haskey(all_covariates, v) || (all_covariates[v] = fill(NaN, n_total))
            all_covariates[v][(row0 + 1):(row0 + n_pts)] .= cov_dict[v]
        end
        row0 += n_pts
    end

    return SmoothEstimates(
        all_labels, all_covariates, all_estimates, all_se,
        all_by_levels
    )
end


# ============================================================================
# partial_residuals
# ============================================================================

"""
    partial_residuals(m::GamModel; select=nothing)

Compute partial residuals for selected smooth terms.
Partial residuals = f̂_j(x) + ε̂, where ε̂ are the working residuals.

Returns a [`PartialResiduals`](@ref) struct in long format (one row per
smooth × observation), with a Plots.jl recipe for scatter overlays.

# Example
```julia
pr = partial_residuals(m)
mask = pr.smooth .== "s(x)"
scatter(pr.x[mask], pr.residual[mask])   # overlay on smooth_estimates
```
"""
function partial_residuals(m::GamModel; select = nothing)
    smooth_indices = _resolve_smooth_select(m, select)
    # WORKING residuals (y - μ)·dη/dμ — on the link scale, where the smooth
    # term contributions live (matching mgcv/gratia)
    n = length(m.y)
    resid = Vector{Float64}(undef, n)
    @inbounds for i in 1:n
        dm = GLM.mueta(m.link, m.linear_predictor[i])
        dm = abs(dm) < eps() ? eps() : dm
        resid[i] = (m.y[i] - m.fitted_values[i]) / dm
    end

    labels = String[]
    xnames = String[]
    xs = Float64[]
    residuals_out = Float64[]
    for si in smooth_indices
        sm = m.smooths[si]
        spec = sm.spec
        length(spec.term_vars) == 1 || continue  # only 1D smooths

        sm_idx = sm.first_para:sm.last_para
        beta_s = m.coefficients[sm_idx]
        # `sm.X` is bitwise `m.X[:, sm_idx]`, and this sits in a per-smooth
        # loop — reassembling the full matrix here would do it once per smooth.
        # Under `discrete=true` it is the reduced `m x k` basis, so multiply on
        # the reduced rows and gather: an `m`-length product plus a gather is
        # cheaper than scattering to `n` rows and multiplying there.
        f_hat = if is_reduced(sm)
            (sm.X * beta_s)[sm.rowmap]
        else
            sm.X * beta_s
        end
        partial_r = f_hat .+ resid

        var = spec.term_vars[1]
        x_vals = Float64.(
            collect(
                Tables.getcolumn(
                    Tables.columntable(
                        _extract_original_data(m, sm)
                    ), var
                )
            )
        )
        append!(labels, fill(spec.label, n))
        append!(xnames, fill(string(var), n))
        append!(xs, x_vals)
        append!(residuals_out, partial_r)
    end
    return PartialResiduals(labels, xnames, xs, residuals_out)
end

# ============================================================================
# data_slice — create evaluation grids
# ============================================================================

"""
    data_slice(m::GamModel; var::Symbol, n=100)

Create an evaluation grid over the smooth containing `var`, with `n` points.
The returned table holds only that smooth's own variables (the grid for
`var`, plus representative values for any co-variables of the same smooth) —
covariates of *other* terms are not included, so pass the result to
`smooth_estimates`-style per-term evaluation rather than whole-model
`predict` on models with several terms.

# Example
```julia
ds = data_slice(m; var = :x, n = 100)    # grid over x
```
"""
function data_slice(m::GamModel; var::Symbol, n::Int = 100, kwargs...)
    sm = nothing
    for s in m.smooths
        if var in s.spec.term_vars
            sm = s
            break
        end
    end
    sm === nothing && throw(ArgumentError("Variable $var not found in any smooth term"))

    grid = _make_smooth_grid(m, sm, n)
    return grid
end

# ============================================================================
# derivatives — finite-difference derivatives of smooth terms
# ============================================================================

"""
    derivatives(m::GamModel; select=nothing, order=1, type=:central,
                n=200, eps=1e-7, level=0.95, interval=:confidence,
                n_sim=10000, seed=11)

Compute derivatives of estimated smooth terms via finite differences.

# Arguments
- `select`: which smooth(s) to compute derivatives for
- `order`: derivative order (1 or 2)
- `type`: `:forward`, `:backward`, or `:central`
- `n`: number of evaluation points
- `eps`: finite difference step size
- `level`: confidence level for intervals
- `interval`: `:confidence` (pointwise) or `:simultaneous`
- `n_sim`: number of simulations for simultaneous intervals
- `seed`: random seed for the simultaneous-interval simulation (default 11,
  so repeated calls agree; pass `seed = nothing` to draw from the global RNG).
  Only consulted when `interval = :simultaneous`
- `unconditional`: use the smoothing-parameter-corrected covariance `Vc`
  for the intervals when the fit provides it (see [`has_vc`](@ref))

Only 1-D smooths are differentiated; smooths of more than one covariate
(including tensor products) are skipped, and selecting one returns an empty
result.

# Returns
A [`DerivativeEstimates`](@ref) struct.

# Example
```julia
d = derivatives(m; select = 1, order = 1, n = 200)
d.derivative, d.lower, d.upper           # slope with 95% CI over d.x
```
"""
function derivatives(
        m::GamModel;
        select = nothing,
        order::Int = 1,
        type::Symbol = :central,
        n::Int = 200,
        eps::Union{Nothing, Real} = nothing,
        level::Float64 = 0.95,
        interval::Symbol = :confidence,
        n_sim::Int = 10000,
        seed = 11,
        unconditional::Bool = false,
    )
    type in (:forward, :backward, :central) ||
        throw(ArgumentError("type must be :forward, :backward, or :central"))
    order in (1, 2) || throw(ArgumentError("order must be 1 or 2"))
    0 < level < 1 || throw(ArgumentError("level must be in (0, 1)"))

    smooth_indices = _resolve_smooth_select(m, select)
    Vcov = _covariance_for(m, unconditional)

    all_labels = String[]
    all_x = Float64[]
    all_deriv = Float64[]
    all_se = Float64[]
    # (finite-difference design matrix, coefficient index range) per smooth,
    # kept for simulating simultaneous intervals
    sim_blocks = Tuple{Matrix{Float64}, UnitRange{Int}}[]

    for si in smooth_indices
        sm = m.smooths[si]
        spec = sm.spec
        length(spec.term_vars) == 1 || continue  # only 1D
        var = spec.term_vars[1]
        sm_idx = sm.first_para:sm.last_para
        beta_s = m.coefficients[sm_idx]
        Vp_s = Vcov[sm_idx, sm_idx]

        grid = _make_smooth_grid(m, sm, n)
        x_vals = Float64.(collect(Tables.getcolumn(grid, var)))
        x_range = length(x_vals) >= 2 ? (maximum(x_vals) - minimum(x_vals)) : 1.0
        x_scale = max(1.0, x_range)
        # Optimal finite-difference step: ~1e-7 for 1st derivative, ~1e-4 * scale
        # (eps_mach^(1/4) scale) for 2nd derivative to avoid dividing rounding noise by h^2.
        h = if eps === nothing
            order == 1 ? 1.0e-7 : 1.0e-4 * x_scale
        else
            Float64(eps)
        end
        # Shift the boundary points inward so central/second differences never
        # step outside the data range (basis extrapolation) — as gratia does
        if length(x_vals) >= 2 && 2 * h < x_range
            x_vals[1] += h
            x_vals[end] -= h
            grid = merge(grid, NamedTuple{(var,)}((x_vals,)))
        end

        if order == 1
            d_hat, d_se, dX = _fd_derivative_1(sm, grid, var, beta_s, Vp_s, h, type)
        else
            d_hat, d_se, dX = _fd_derivative_2(sm, grid, var, beta_s, Vp_s, h, type)
        end

        append!(all_labels, fill(spec.label, length(d_hat)))
        append!(all_x, x_vals)
        append!(all_deriv, d_hat)
        append!(all_se, d_se)
        push!(sim_blocks, (dX, sm_idx))
    end

    # Confidence intervals
    if interval == :simultaneous && !isempty(all_deriv)
        rng = seed === nothing ? default_rng() : MersenneTwister(seed)
        crit = _simultaneous_critical(sim_blocks, all_se, Vcov, n_sim, level, rng)
    else
        crit = dquantile(DNormal(), (1 + level) / 2)
    end

    lower = all_deriv .- crit .* all_se
    upper = all_deriv .+ crit .* all_se

    return DerivativeEstimates(all_labels, all_x, all_deriv, all_se, lower, upper, order, type)
end

# ============================================================================
# Posterior simulation
# ============================================================================

"""
    posterior_samples(m::GamModel; n=1000, seed=nothing,
                     unconditional=false)

Draw `n` samples from the posterior distribution of model coefficients
β̃ ~ MVN(β̂, Vp).

`unconditional=true` draws from the smoothing-parameter-uncertainty
corrected covariance `Vc` when the fit provides it (see [`has_vc`](@ref));
on fits without `Vc` (fixed `sp`, GCV/UBRE, `bam`/`scam`/GAMM) it warns and
uses `Vp`.

Returns an `n × p` matrix where each ROW is a posterior draw.

# Example
```julia
ps = posterior_samples(m; n = 1000, seed = 1)   # draws from N(β̂, Vp)
size(ps)                                        # (1000, n_coef)
```
"""
function posterior_samples(
        m::GamModel;
        n::Int = 1000,
        seed = nothing,
        unconditional::Bool = false,
    )
    rng = seed === nothing ? default_rng() : MersenneTwister(seed)
    return _posterior_samples(rng, m; n = n, unconditional = unconditional)
end

function _posterior_samples(
        rng::AbstractRNG, m::GamModel;
        n::Int, unconditional::Bool = false
    )
    Vcov = _covariance_for(m, unconditional)
    beta_hat = m.coefficients
    p = length(beta_hat)

    # Ensure Vp is symmetric positive semi-definite
    Vp_sym = Symmetric(Vcov)
    eig = eigen(Vp_sym)
    eig_vals = max.(eig.values, 0.0)
    L = eig.vectors * Diagonal(sqrt.(eig_vals))

    draws = Matrix{Float64}(undef, n, p)
    z = Vector{Float64}(undef, p)
    for i in 1:n
        randn!(rng, z)
        draws[i, :] = beta_hat .+ L * z
    end
    return draws
end

"""
    fitted_samples(m::GamModel; n=100, data=nothing, seed=nothing,
                   scale=:response, unconditional=false)

Draw posterior samples of fitted values. For each draw β̃ from the posterior,
computes Xβ̃ (on the link or response scale).

# Returns
An `n_obs × n_draws` matrix of fitted value draws.

# Example
```julia
fs = fitted_samples(m; n = 100, seed = 1)   # posterior draws of μ̂
mean(fs; dims = 2)
```
"""
function fitted_samples(
        m::GamModel;
        n::Int = 100,
        data = nothing,
        seed = nothing,
        scale::Symbol = :response,
        unconditional::Bool = false,
    )
    rng = seed === nothing ? default_rng() : MersenneTwister(seed)
    return _fitted_samples(
        rng, m; n = n, data = data, scale = scale,
        unconditional = unconditional
    )
end

function _fitted_samples(
        rng::AbstractRNG, m::GamModel;
        n::Int, data, scale::Symbol, unconditional::Bool = false
    )
    scale in (:response, :link, :linear_predictor) ||
        throw(ArgumentError("scale must be :response or :link"))

    draws = _posterior_samples(rng, m; n = n, unconditional = unconditional)

    if data === nothing
        X = model_matrix(m)
    else
        X = _build_prediction_matrix(m, data)
    end

    eta_draws = X * draws'

    if scale == :response
        return GLM.linkinv.(Ref(m.link), eta_draws)
    else
        return eta_draws
    end
end

"""
    smooth_samples(m::GamModel; select=nothing, n=100, n_grid=100,
                   seed=nothing)

Draw posterior samples of smooth functions evaluated on a grid.

# Returns
A Dict mapping smooth labels to `(x_grid, samples_matrix)` where
`samples_matrix` is `n_grid × n_draws`.

# Example
```julia
ss = smooth_samples(m; select = 1, n = 50)  # posterior draws of one smooth
```
"""
function smooth_samples(
        m::GamModel;
        select = nothing,
        n::Int = 100,
        n_grid::Int = 100,
        seed = nothing,
    )
    draws = posterior_samples(m; n = n, seed = seed)
    smooth_indices = _resolve_smooth_select(m, select)

    result = Dict{String, Tuple{Vector{Float64}, Matrix{Float64}}}()
    for si in smooth_indices
        sm = m.smooths[si]
        spec = sm.spec
        length(spec.term_vars) == 1 || continue

        var = spec.term_vars[1]
        sm_idx = sm.first_para:sm.last_para
        grid = _make_smooth_grid(m, sm, n_grid)
        X_pred = predict_matrix(sm, grid)
        x_vals = Float64.(collect(Tables.getcolumn(grid, var)))

        beta_draws = draws[:, sm_idx]  # n × k
        f_draws = X_pred * beta_draws'  # n_grid × n

        result[spec.label] = (x_vals, f_draws)
    end
    return result
end

"""
    predicted_samples(m::GamModel; n=100, data=nothing, seed=nothing)

Draw posterior predictive samples (fitted values + observation noise).
Coefficient draws and observation noise consume successive draws from one RNG,
so an explicit `seed` is reproducible without reusing the coefficient draws
as observation noise.

# Returns
An `n_obs × n_draws` matrix of predicted values.

# Example
```julia
ys = predicted_samples(m; n = 100, seed = 1)  # new-response draws
```
"""
function predicted_samples(
        m::GamModel;
        n::Int = 100,
        data = nothing,
        seed = nothing,
    )
    rng = seed === nothing ? default_rng() : MersenneTwister(seed)
    mu_draws = _fitted_samples(rng, m; n = n, data = data, scale = :response)
    n_obs, n_draws = size(mu_draws)

    y_draws = similar(mu_draws)
    for j in 1:n_draws
        for i in 1:n_obs
            y_draws[i, j] = _random_from_family(rng, m.family, mu_draws[i, j], m.scale)
        end
    end
    return y_draws
end

# ============================================================================
# Enhanced diagnostics
# ============================================================================

"""
    appraise(m::GamModel; type=:deviance, method=:simulate, n_sim=50, seed=11)

Compute model diagnostic data for standard residual checking plots:
QQ plot, residuals vs linear predictor, histogram of residuals,
and observed vs fitted.

`type` selects the residuals used for the QQ panel: `:deviance` (default),
`:pearson`, or `:response`. `method` selects the QQ reference quantiles:
`:simulate` (default, matching gratia) simulates `n_sim` response sets from
the fitted model and uses the mean of the sorted simulated residuals as the
reference; `:normal` uses normal-theory quantiles. Simulation is available
for Normal, Poisson, Bernoulli/Binomial, Gamma, NegBin, and the quasi
families; other families require `method=:normal`.

The `:simulate` reference quantiles are drawn with `seed` (default 11), so
repeated calls on one fit give the same QQ panel and a checked-in figure does
not change on every re-render. Pass `seed = nothing` to draw from the global
RNG instead. The randomness here is an implementation detail of the diagnostic
rather than a sample the caller asked for, which is why it is seeded by
default — unlike [`posterior_samples`](@ref) and the other `*_samples`
functions, where fresh draws are the point and the default stays unseeded.

Returns an [`AppraiseData`](@ref) struct.

# Example
```julia
ad = appraise(m)                       # simulated reference bands (default)
ad = appraise(m; method = :normal)     # normal-theory reference
plot(ad)                               # with Plots.jl loaded
```
"""
function appraise(
        m::GamModel; type::Symbol = :deviance,
        method::Symbol = :simulate, n_sim::Int = 50, seed = 11
    )
    type in (:deviance, :pearson, :response) || throw(
        ArgumentError(
            "type must be :deviance, :pearson, or :response, got :$type"
        )
    )
    method in (:simulate, :normal) || throw(
        ArgumentError(
            "method must be :simulate or :normal, got :$method"
        )
    )

    dev_resid = residuals(m; type = :deviance)
    prs_resid = residuals(m; type = :pearson)
    eta = m.linear_predictor
    y = m.y
    mu = m.fitted_values

    # QQ plot data — standardized residuals of the requested type. Divide by
    # sqrt(scale) so that well-specified models show points on y=x
    qq_resid = type == :deviance ? dev_resid :
        type == :pearson ? prs_resid :
        residuals(m; type = :response)
    n = length(qq_resid)
    sc = max(m.scale, eps())
    sorted = sort(qq_resid ./ sqrt(sc))

    if method == :simulate
        _appraise_can_simulate(m.family) || throw(
            ArgumentError(
                "appraise(method=:simulate) does not support $(nameof(typeof(m.family))); " *
                    "use method=:normal"
            )
        )
        rng = seed === nothing ? default_rng() : MersenneTwister(seed)
        # Reference quantiles: mean of sorted simulated standardized
        # residuals under the fitted model (mgcv qq.gam / gratia convention)
        acc = zeros(n)
        ysim = Vector{Float64}(undef, n)
        wt = m.weights
        for _ in 1:n_sim
            @inbounds for i in 1:n
                ysim[i] = _random_from_family(rng, m.family, mu[i], m.scale)
            end
            r = type == :deviance ? _deviance_residuals(m.family, ysim, mu, wt) :
                type == :pearson ?
                sqrt.(wt) .* (ysim .- mu) ./ sqrt.(max.(_variance(m.family, mu), eps())) :
                ysim .- mu
            acc .+= sort(r ./ sqrt(sc))
        end
        theoretical = acc ./ n_sim
    else
        theoretical = [dquantile(DNormal(), (i - 0.5) / n) for i in 1:n]
    end

    return AppraiseData(dev_resid, prs_resid, eta, y, mu, theoretical, sorted)
end

"""Families for which `appraise(method=:simulate)` can draw responses."""
_appraise_can_simulate(family) =
    family isa Union{
    Normal, Poisson, Bernoulli, Binomial, Gamma,
    NegBinFamily, QuasiPoissonFamily, QuasiBinomialFamily,
}

"""
    rootogram(m::GamModel; max_count=nothing)

Compute rootogram data for count models (Poisson, quasi-Poisson,
Negative Binomial). Other families throw an `ArgumentError`.

Returns a [`RootogramData`](@ref) struct.

# Example
```julia
m = gam(@formula(y ~ s(x)), df, Poisson())
rg = rootogram(m)
rg.observed, rg.expected
```
"""
function rootogram(m::GamModel; max_count = nothing)
    (
        m.family isa Poisson || m.family isa QuasiPoissonFamily ||
            m.family isa NegBinFamily
    ) || throw(
        ArgumentError(
            "rootogram supports count families (Poisson, quasi-Poisson, NegBin); " *
                "got $(typeof(m.family))"
        )
    )
    y_int = round.(Int, m.y)
    mu = m.fitted_values

    if max_count === nothing
        max_count = maximum(y_int) + 1
    end
    counts = 0:max_count

    # Observed frequencies
    obs_freq = zeros(length(counts))
    for yi in y_int
        if 0 <= yi <= max_count
            obs_freq[yi + 1] += 1
        end
    end

    # Expected frequencies under the fitted model
    n = length(mu)
    exp_freq = zeros(length(counts))
    for c in counts
        total = 0.0
        for i in 1:n
            total += _count_prob(m.family, mu[i], m.scale, c)
        end
        exp_freq[c + 1] = total
    end

    return RootogramData(
        collect(counts),
        obs_freq,
        exp_freq,
        sqrt.(obs_freq),
        sqrt.(exp_freq),
    )
end

"""
    model_edf(m::GamModel)

Overall effective degrees of freedom of the model (sum of all smooth EDFs
plus parametric terms).

# Example
```julia
model_edf(m)     # total effective degrees of freedom
```
"""
model_edf(m::GamModel) = m.edf_total

"""
    overview(m::GamModel)

Tidy summary table of all smooth terms, their types, dimensions,
basis sizes, and effective degrees of freedom.

Returns an [`OverviewTable`](@ref) struct.

# Example
```julia
overview(m)      # per-smooth basis, k, EDF, and EDF/k table
```
"""
function overview(m::GamModel)
    labels = String[]
    types = String[]
    dims = Int[]
    k_vals = Int[]
    edfs = Float64[]
    ratios = Float64[]

    for (i, sm) in enumerate(m.smooths)
        spec = sm.spec
        push!(labels, spec.label)
        push!(types, string(typeof(spec.basis)))
        push!(dims, length(spec.term_vars))
        k = size(sm.X, 2)
        push!(k_vals, k)
        e = m.edf[i]
        push!(edfs, e)
        push!(ratios, e / k)
    end

    return OverviewTable(labels, types, dims, k_vals, edfs, ratios)
end

# ============================================================================
# show methods
# ============================================================================

function Base.show(io::IO, se::SmoothEstimates)
    unique_smooths = unique(se.smooth)
    n = length(se.estimate)
    println(io, "SmoothEstimates: $(length(unique_smooths)) smooth(s), $n evaluation points")
    for s in unique_smooths
        mask = se.smooth .== s
        println(io, "  $s: $(count(mask)) points")
    end
    return
end

function Base.show(io::IO, de::DerivativeEstimates)
    unique_smooths = unique(de.smooth)
    return println(io, "DerivativeEstimates (order=$(de.order), type=$(de.type)): $(length(unique_smooths)) smooth(s)")
end

function Base.show(io::IO, pr::PartialResiduals)
    n_smooth = length(unique(pr.smooth))
    println(io, "PartialResiduals: $(length(pr.residual)) rows across $n_smooth smooth(s)")
    return print(io, "  smooths: ", join(unique(pr.smooth), ", "))
end

function Base.show(io::IO, ad::AppraiseData)
    println(io, "AppraiseData: $(length(ad.observed)) observations")
    return @printf(
        io, "  Deviance residuals: min=%.3f, max=%.3f\n",
        minimum(ad.residuals_deviance), maximum(ad.residuals_deviance)
    )
end

function Base.show(io::IO, rd::RootogramData)
    return println(io, "RootogramData: counts $(rd.count[1]):$(rd.count[end])")
end

function Base.show(io::IO, ov::OverviewTable)
    println(io, "GAM Overview: $(length(ov.label)) smooth term(s)")
    println(io, "─"^65)
    @printf(
        io, "%-20s %-12s %5s %5s %8s %8s\n",
        "Smooth", "Type", "Dim", "k", "EDF", "k-ratio"
    )
    println(io, "─"^65)
    for i in eachindex(ov.label)
        tname = _short_type_name(ov.smooth_type[i])
        @printf(
            io, "%-20s %-12s %5d %5d %8.2f %8.3f\n",
            ov.label[i], tname, ov.dimension[i], ov.basis_size[i],
            ov.edf[i], ov.edf_ratio[i]
        )
    end
    return println(io, "─"^65)
end

# ============================================================================
# Internal helpers
# ============================================================================

"""Resolve smooth selection to integer indices."""
function _resolve_smooth_select(m::GamModel, select)
    if select === nothing
        return 1:m.n_smooth
    elseif select isa Integer
        return [select]
    elseif select isa AbstractVector{<:Integer}
        return select
    elseif select isa AbstractString
        idx = _find_smooth_by_name(m, select)
        idx === nothing && throw(ArgumentError("Smooth '$select' not found"))
        return [idx]
    elseif select isa AbstractVector{<:AbstractString}
        indices = Int[]
        for lab in select
            idx = _find_smooth_by_name(m, lab)
            idx === nothing && throw(ArgumentError("Smooth '$lab' not found"))
            push!(indices, idx)
        end
        return indices
    else
        throw(ArgumentError("select must be nothing, Int, String, or Vector"))
    end
end

"""Find smooth by exact label match or partial variable-name match."""
function _find_smooth_by_name(m::GamModel, name::AbstractString)
    # Exact match first
    idx = findfirst(s -> s.spec.label == name, m.smooths)
    idx !== nothing && return idx
    # Strip trailing ) for partial match: "s(x0)" → prefix "s(x0"
    if endswith(name, ")")
        prefix = name[1:(end - 1)]
        idx = findfirst(
            s -> startswith(s.spec.label, prefix * ",") ||
                startswith(s.spec.label, prefix * ")"),
            m.smooths
        )
        idx !== nothing && return idx
    end
    # Try matching just the variable name: "x0" matches "s(x0,bs=tp)"
    idx = findfirst(
        s -> length(s.spec.term_vars) == 1 && string(s.spec.term_vars[1]) == name,
        m.smooths
    )
    return idx
end

"""Build an evaluation grid for a smooth term."""
function _make_smooth_grid(m::GamModel, sm::ConstructedSmooth, n::Int)
    spec = sm.spec
    vars = spec.term_vars
    data = Dict{Symbol, Vector{Float64}}()

    for v in vars
        x_col = _get_covariate_from_model(m, sm, v)
        x_lo, x_hi = extrema(x_col)
        data[v] = collect(range(x_lo, x_hi; length = n))
    end

    spec.by === nothing &&
        return NamedTuple{Tuple(vars)}(Tuple(data[v] for v in vars))

    # A `by=` smooth needs its by column on the grid: `predict_matrix` reads
    # it to apply the same transform it used when fitting. Omitting it threw
    # `FieldError: type NamedTuple has no field ...` from every grid-based
    # entry point (`smooth_estimates`, `derivatives`, `partial_residuals`,
    # `data_slice`), so `by=` smooths were unreachable through all of them.
    by_col = _raw_by_column(m, sm)
    by_sym = spec.by
    if eltype(by_col) <: Real
        # Numeric `by`: the term contributes z * f(x), so evaluating at z = 1
        # returns the varying coefficient f(x) itself — the curve users mean
        # when they ask to see the smooth.
        names = (vars..., by_sym)
        vals = ((data[v] for v in vars)..., ones(n))
        return NamedTuple{names}(vals)
    end
    # Factor `by`: the term is one separate curve per level, so evaluate the
    # whole grid once per level and let the caller split on the level.
    levels = spec.xt[:_by_levels]
    L = length(levels)
    names = (vars..., by_sym)
    vals = ((repeat(data[v], L) for v in vars)..., repeat(levels, inner = n))
    return NamedTuple{names}(vals)
end

"""
Raw (unconverted) `by` column from the model's stored data.

Separate from `_get_covariate_from_model`, which converts to `Float64` — a
factor `by` is a string/categorical column and must keep its own type so it
can be matched against `xt[:_by_levels]`.
"""
function _raw_by_column(m::GamModel, sm::ConstructedSmooth)
    by_sym = sm.spec.by
    if m.data !== nothing
        ct = Tables.columntable(m.data)
        if by_sym in Tables.columnnames(ct)
            return collect(Tables.getcolumn(ct, by_sym))
        end
    end
    throw(
        ArgumentError(
            "by= variable :$by_sym for smooth $(sm.spec.label) is not available " *
                "in the model's stored data — supply the evaluation data explicitly " *
                "via the `data=` keyword"
        )
    )
end

"""Extract covariate values from the model's original data."""
function _get_covariate_from_model(m::GamModel, sm::ConstructedSmooth, varname::Symbol)
    if m.data !== nothing
        ct = Tables.columntable(m.data)
        if varname in Tables.columnnames(ct)
            return Float64.(collect(Tables.getcolumn(ct, varname)))
        end
    end
    throw(
        ArgumentError(
            "Covariate :$varname for smooth $(sm.spec.label) is not available in " *
                "the model's stored data — supply the evaluation data explicitly"
        )
    )
end

"""Extract original data for a smooth's covariates."""
function _extract_original_data(m::GamModel, sm::ConstructedSmooth)
    spec = sm.spec
    vars = spec.term_vars
    data = Dict{Symbol, Vector{Float64}}()
    for v in vars
        data[v] = _get_covariate_from_model(m, sm, v)
    end
    return NamedTuple{Tuple(vars)}(Tuple(data[v] for v in vars))
end

"""Build the full prediction matrix for new data."""
function _build_prediction_matrix(m::GamModel, newdata)
    return _gam_prediction_matrix(m, newdata)
end

"""First-order finite difference derivative (whole grid in one basis call)."""
function _fd_derivative_1(sm, grid, var, beta_s, Vp_s, eps, type)
    if type == :forward
        X_plus = predict_matrix(sm, _shifted_grid_all(grid, var, eps))
        X_base = predict_matrix(sm, grid)
        dX = (X_plus .- X_base) ./ eps
    elseif type == :backward
        X_base = predict_matrix(sm, grid)
        X_minus = predict_matrix(sm, _shifted_grid_all(grid, var, -eps))
        dX = (X_base .- X_minus) ./ eps
    else  # central
        X_plus = predict_matrix(sm, _shifted_grid_all(grid, var, eps))
        X_minus = predict_matrix(sm, _shifted_grid_all(grid, var, -eps))
        dX = (X_plus .- X_minus) ./ (2 * eps)
    end

    d_hat = dX * beta_s
    d_se = sqrt.(max.(vec(sum((dX * Vp_s) .* dX; dims = 2)), 0.0))
    return d_hat, d_se, dX
end

"""Second-order finite difference derivative (whole grid in one basis call)."""
function _fd_derivative_2(sm, grid, var, beta_s, Vp_s, eps, type)
    X_plus = predict_matrix(sm, _shifted_grid_all(grid, var, eps))
    X_minus = predict_matrix(sm, _shifted_grid_all(grid, var, -eps))
    X_base = predict_matrix(sm, grid)
    dX = (X_plus .- 2 .* X_base .+ X_minus) ./ (eps^2)

    d_hat = dX * beta_s
    d_se = sqrt.(max.(vec(sum((dX * Vp_s) .* dX; dims = 2)), 0.0))
    return d_hat, d_se, dX
end

"""Copy of `grid` with the column `var` shifted by `shift` (all rows at once)."""
function _shifted_grid_all(grid, var, shift)
    keys_tuple = Tuple(keys(grid))
    return NamedTuple{keys_tuple}(
        Tuple(
            k == var ? grid[k] .+ shift : grid[k] for k in keys_tuple
        )
    )
end

"""
Critical value for simultaneous confidence intervals via MVN simulation
(Ruppert–Wand–Carroll): draw b ~ MVN(0, Vp), form the derivative draws
through the stored finite-difference matrices, and take the `level`
quantile of maxᵢ |dᵢ| / seᵢ over the whole grid.
"""
function _simultaneous_critical(sim_blocks, se_all, Vcov, n_sim, level, rng)
    p = size(Vcov, 1)
    Vp_sym = Symmetric(Matrix(Vcov))
    eig = eigen(Vp_sym)
    eig_vals = max.(eig.values, 0.0)
    L = eig.vectors * Diagonal(sqrt.(eig_vals))

    max_t = Vector{Float64}(undef, n_sim)
    z = Vector{Float64}(undef, p)
    b = Vector{Float64}(undef, p)
    for s in 1:n_sim
        randn!(rng, z)
        mul!(b, L, z)
        t = 0.0
        pos = 0
        for (dX, idxr) in sim_blocks
            db = dX * view(b, idxr)
            @inbounds for i in eachindex(db)
                pos += 1
                sei = max(se_all[pos], eps())
                t = max(t, abs(db[i]) / sei)
            end
        end
        max_t[s] = t
    end
    return quantile(max_t, level)
end

"""Generate a random observation from the model family."""
function _random_from_family(rng::AbstractRNG, family, mu, scale)
    if family isa Normal
        return mu + randn(rng) * sqrt(scale)
    elseif family isa Poisson || family isa QuasiPoissonFamily
        lam = max(mu, 1.0e-10)
        return Float64(rand(rng, DPoisson(lam)))
    elseif family isa Bernoulli || family isa Binomial || family isa QuasiBinomialFamily
        p = clamp(mu, 1.0e-10, 1 - 1.0e-10)
        return Float64(rand(rng) < p)
    elseif family isa NegBinFamily
        theta = family.theta
        p_nb = theta / (theta + max(mu, 1.0e-10))
        return Float64(rand(rng, DNegBin(theta, p_nb)))
    elseif family isa Gamma
        shape = 1.0 / scale
        sc = mu / shape
        return rand(rng, Distributions.Gamma(shape, sc))
    else
        # Default: Gaussian noise
        return mu + randn(rng) * sqrt(max(scale, 1.0e-10))
    end
end

"""Probability of count c under the fitted model."""
function _count_prob(family, mu, scale, c::Int)
    if family isa Poisson || family isa QuasiPoissonFamily
        lam = max(mu, 1.0e-10)
        return pdf(DPoisson(lam), c)
    elseif family isa NegBinFamily
        theta = family.theta
        p_nb = theta / (theta + mu)
        return pdf(DNegBin(theta, p_nb), c)
    else
        return 0.0  # rootogram only for count models
    end
end

"""Shorten type name for display."""
function _short_type_name(full_name::String)
    m = match(r"(\w+)$", full_name)
    return m === nothing ? full_name : m.captures[1]
end

# ============================================================================
# Tables.jl interface — diagnostics results as column tables
# ============================================================================
# The long-format result structs are directly consumable by DataFrame(...) and
# any Tables.jl sink. Scalar metadata fields (e.g. DerivativeEstimates.order)
# are not columns.

Tables.istable(::Type{PartialResiduals}) = true
Tables.columnaccess(::Type{PartialResiduals}) = true
Tables.columns(pr::PartialResiduals) =
    (smooth = pr.smooth, xname = pr.xname, x = pr.x, residual = pr.residual)

Tables.istable(::Type{SmoothEstimates}) = true
Tables.columnaccess(::Type{SmoothEstimates}) = true
function Tables.columns(se::SmoothEstimates)
    cov_syms = sort(collect(keys(se.covariates)))
    names = (:smooth, cov_syms..., :estimate, :se)
    vals = (se.smooth, (se.covariates[v] for v in cov_syms)..., se.estimate, se.se)
    return NamedTuple{names}(vals)
end

Tables.istable(::Type{DerivativeEstimates}) = true
Tables.columnaccess(::Type{DerivativeEstimates}) = true
Tables.columns(d::DerivativeEstimates) =
    (
    smooth = d.smooth, x = d.x, derivative = d.derivative,
    se = d.se, lower = d.lower, upper = d.upper,
)
