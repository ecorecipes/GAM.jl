# Outer iteration — smoothing parameter optimization
#
# Two optimizers available (selected via control.sp_optimizer):
#   :efs    — Extended Fellner-Schall (Wood & Fasiolo 2017). Default.
#             Fast, monotonically convergent, 1 PIRLS per outer iteration.
#   :newton — Newton's method with autodiff Hessian via ForwardDiff.
#             Computes exact Hessian of conditional REML w.r.t. log(sp).
#             More expensive per step but fewer iterations for difficult
#             problems, and reaches a better optimum on the shrinkage bases.
#             Multi-penalty blocks (te/ti/t2, bs=:ad, bs=:fs, select=true) are
#             covered: the penalty reparameterization itself is not
#             differentiable, so its log-determinant supplies analytic first
#             and second derivatives for ForwardDiff to chain through
#             (`_stable_penalty_derivs2`, reml.jl). A non-finite Hessian still
#             falls back to :efs with a warning. See `gam_control`.
#   Only REML/ML use these; GCV/UBRE/NCV are optimized directly below.

using ForwardDiff

# Response-magnitude-relative floor for scale estimates: an absolute 1e-10
# floor silently inflates the scale (and hence the EFS smoothing-parameter
# updates, oversmoothing) when the response lives on a tiny scale like 1e-8;
# a relative floor keeps fits invariant to rescaling y.
_scale_floor(y::AbstractVector{<:Real}) =
    1.0e-10 * max(sum(abs2, y .- (sum(y) / length(y))) / max(length(y) - 1, 1), eps())

# Score-based stopping of the smoothing-parameter iteration.
#
# Once the criterion stops moving the iteration should end even if a smoothing
# parameter still wanders (a term on a flat ridge at λ ~ 1e7, or a limit cycle with
# the step multiplier). But a flat score alone is not convergence: EFS converges
# linearly and the REML score is very flat near its optimum, so a step that moves
# the score by a relative 1e-7 can leave the smoothing parameter a factor of two
# short, and what is computed from the fit follows the smoothing parameter, not the
# score. With one smooth of a covariate that enters almost linearly, the score at
# λ = 60 and at the optimum λ = 118 differs in the ninth digit while the effective
# degrees of freedom are 2.33 and 2.18; the iteration used to stop at 60 (mgcv's
# Newton iteration stops at 109 at its default tolerance).
#
# So the first flat step no longer ends the iteration. It ends at a flat step once
# the fit has stopped moving as well (effective degrees of freedom steady to
# `OUTER_EDF_TOL`), and in any case `OUTER_FLAT_GRACE` iterations after the first
# flat step, which bounds the cost on a ridge or a cycle where the degrees of
# freedom never settle (an adaptive smooth whose smoothing parameters drift
# towards zero is one) at that many iterations beyond where it stopped before.
#
# `OUTER_EDF_TOL` is not to be tightened without care. A term that should shrink
# onto its null space sits on a ridge where λ → ∞ and the degrees of freedom
# approach their limit geometrically: at 1e-8 a quantile fit of a straight line
# walked to the log-λ clamp, where P-IRLS no longer converged; at 1e-6 it stops
# as before.
const OUTER_EDF_TOL = 1.0e-6
const OUTER_FLAT_GRACE = 30

mutable struct _FlatScore
    first_flat::Int      # outer iteration of the first flat step; 0 before it
    iteration::Int
    edf::Float64
end
_FlatScore() = _FlatScore(0, 0, NaN)

# Call once per outer iteration with whether the score was flat over the step
# and the current effective degrees of freedom; `true` means stop.
function _flat_score_stop!(state::_FlatScore, flat::Bool, edf::Float64)
    previous = state.edf
    state.edf = edf
    state.iteration += 1
    flat && state.first_flat == 0 && (state.first_flat = state.iteration)
    state.first_flat == 0 && return false
    state.iteration - state.first_flat >= OUTER_FLAT_GRACE && return true
    return flat && isfinite(previous) &&
        abs(edf - previous) < OUTER_EDF_TOL * (1.0 + abs(edf))
end

"""
    outer_iteration(X, y, smooths, penalty, family, link;
                    method, weights, control)

Run the outer iteration to optimize smoothing parameters.
Uses the Extended Fellner-Schall (EFS) method for robust convergence.
Returns `(log_sp, result, outer_converged, outer_iterations)` — callers that
destructure only the first two values keep working.
"""
function outer_iteration(
        X::Matrix{Float64}, y::Vector{Float64},
        smooths::Vector{<:ConstructedSmooth},
        penalty::PenaltySetup,
        family::UnivariateDistribution, link::GLM.Link;
        method::Symbol = :REML,
        weights::Vector{Float64} = ones(length(y)),
        offset::Vector{Float64} = zeros(length(y)),
        start::Union{Vector{Float64}, Nothing} = nothing,
        control::GamControl = gam_control(),
        nei::Union{NeighbourhoodStructure, Nothing} = nothing
    )

    n, p = size(X)
    n_sp = length(penalty.sp)

    if n_sp == 0 || all(penalty.fixed)
        S_total = total_penalty(penalty, penalty.sp, p)
        result = pirls(
            X, y, S_total, family, link;
            weights = weights, offset = offset, start = start, control = control
        )
        return penalty.sp, result, true, 0
    end

    # GCV/UBRE are optimized directly (criterion evaluated at full P-IRLS
    # refits); the EFS/Newton machinery below targets REML/ML.
    if method == :GCV || method == :UBRE || method == :NCV
        if method == :UBRE && _needs_scale_estimate(family)
            throw(
                ArgumentError(
                    ":UBRE assumes a known scale parameter; use :GCV or :REML " *
                        "for $(typeof(family).name.name) models"
                )
            )
        end
        return _outer_iteration_criterion(
            X, y, penalty, family, link,
            method, weights, offset, start, control; nei = nei
        )
    end

    log_sp = copy(penalty.sp)
    prev_result = nothing
    outer_converged = false
    outer_iters = 0

    has_offset = any(!=(0.0), offset)
    # The cached Gaussian fast path does not carry an offset; route offset
    # fits through the general P-IRLS, which handles it.
    is_gaussian_identity = family isa Normal && link isa GLM.IdentityLink &&
        !has_offset
    XtWX_cached = nothing
    Xty_cached = nothing
    Xw_buf = similar(X)  # pre-allocate buffer

    if is_gaussian_identity
        # Precompute X'WX and X'Wy once — both are constant
        XtWX_cached = zeros(p, p)
        @inbounds for i in 1:n
            sw = sqrt(weights[i])
            for j in 1:p
                Xw_buf[i, j] = X[i, j] * sw
            end
        end
        BLAS.syrk!('U', 'T', 1.0, Xw_buf, 0.0, XtWX_cached)
        @inbounds for j in 1:p
            for k in (j + 1):p
                XtWX_cached[k, j] = XtWX_cached[j, k]
            end
        end
        Xty_cached = X' * (weights .* y)
    end

    A_buf = zeros(p, p)
    A_buf_copy = zeros(p, p)
    Ainv_buf = zeros(p, p)
    S_total = zeros(p, p)
    XtWX_cur_buf = zeros(p, p)
    efs_mult = 1.0  # Step multiplier for EFS (reduced on failed steps)
    # Newton is not available for every model. Its Hessian comes from
    # ForwardDiff, and that Hessian can come back non-finite — some `bs=:re`
    # fits drive a smoothing parameter far enough that the conditional score
    # overflows. Rather than predict which, try Newton and degrade to the EFS
    # step on any failure, warning once.
    #
    # Multi-penalty blocks (te/ti/t2, adaptive, fs, and any smooth under
    # `select=true`) used to land here unconditionally: their stable penalty
    # reparameterization (`_stable_penalty_factor`) is not differentiable, and
    # loosening its type annotations would not have made it so. Its
    # log-determinant now carries analytic first and second derivatives that
    # ForwardDiff chains through instead — the same route mgcv takes.
    newton_unavailable = false

    flat_score = _FlatScore()
    for outer_iter in 1:(control.outer_maxit)
        # Inner: P-IRLS for current smoothing parameters
        total_penalty!(S_total, penalty, log_sp, p)

        if is_gaussian_identity
            # Direct solve — no IRLS iteration, no O(np²) recompute
            result = pirls_gaussian(
                X, y, S_total, XtWX_cached, Xty_cached;
                weights = weights
            )
        else
            beta_start = prev_result === nothing ? start : prev_result.coefficients
            result = pirls(
                X, y, S_total, family, link;
                weights = weights, offset = offset, start = beta_start,
                control = control
            )
        end

        if !result.converged && control.trace
            @warn "P-IRLS did not converge at outer iteration $outer_iter"
        end

        outer_iters = outer_iter
        beta = result.coefficients
        w = result.working_weights
        dev = result.deviance

        # Scale for the EFS update and its step-control score. For Gaussian
        # this is mgcv's efsudr rule, φ̂ = pearson / (n − edf); for other
        # families with an estimated scale it is the profiling root, so the
        # optimizer targets the same criterion `reml_score` reports. See
        # `_efs_criterion_scale`.
        edf_total = sum(result.edf_vec)
        scale_est = _efs_criterion_scale(
            family, y, weights, dev, beta,
            S_total, result.pearson, edf_total, n, p, penalty, method,
            control.gamma
        )

        # Smoothing parameter update
        if XtWX_cached !== nothing
            copyto!(A_buf, XtWX_cached)
            @inbounds for j in 1:p, k in 1:p
                A_buf[j, k] += S_total[j, k]
            end
        else
            _build_XtWX_plus_S!(A_buf, X, w, S_total, p, n, Xw_buf)
        end
        copyto!(A_buf_copy, A_buf)
        A_chol = _protected_cholesky!(A_buf_copy)
        fill!(Ainv_buf, 0.0)
        @inbounds for i in 1:p
            Ainv_buf[i, i] = 1.0
        end
        ldiv!(A_chol, Ainv_buf)
        Ainv = Ainv_buf

        log_sp_new = copy(log_sp)
        max_change = 0.0

        newton_ok = false
        if control.sp_optimizer == :newton && !newton_unavailable
            # Newton with autodiff Hessian on conditional REML.
            # Differentiates REML score w.r.t. log_sp, holding β and w fixed.
            try
                nsp, nmc, nsc = _newton_sp_update(
                    log_sp, X, beta, w, dev, penalty, family, method,
                    scale_est, n, p, edf_total, y, weights, control
                )
                if all(isfinite, nsp) && isfinite(nmc)
                    log_sp_new, max_change = nsp, nmc
                    # Score-based convergence, the same backstop the EFS branch
                    # applies below. Without it a `t2`/`ad`/`fs` fit runs to
                    # `outer_maxit` and reports non-convergence while sitting
                    # at a better criterion than EFS reached: those models have
                    # a smoothing parameter on a flat ridge at λ ~ 1e7, where
                    # log λ keeps moving and the objective does not.
                    if outer_iter > 1 && isfinite(nsc)
                        _flat_score_stop!(
                            flat_score, nsc < control.epsilon,
                            edf_total
                        ) && (max_change = 0.0)
                    end
                    newton_ok = true
                else
                    newton_unavailable = true
                    @warn "sp_optimizer = :newton produced a non-finite step " *
                        "for this model; falling back to :efs (Extended " *
                        "Fellner-Schall) for the remaining iterations." maxlog = 1
                end
            catch err
                newton_unavailable = true
                @warn "sp_optimizer = :newton is unavailable for this model " *
                    "($(typeof(err))); falling back to :efs (Extended " *
                    "Fellner-Schall) for the remaining iterations." maxlog = 1
            end
        end
        if !newton_ok
            # EFS update (default) — Wood & Fasiolo (2017)
            log_sp_new = _efs_sp_update(
                log_sp, beta, Ainv, penalty,
                scale_est, efs_mult
            )
            max_change = maximum(abs.(log_sp_new .- log_sp))

            # Step halving: verify REML improves, halve mult if not.
            # This matches mgcv's efsudr which reduces mult on failed steps.
            if outer_iter > 1 && max_change > control.epsilon
                # Reuse A_buf which already contains XtWX + S_total;
                # extract XtWX = A_buf - S_total
                @inbounds for j in 1:p, k in 1:p
                    XtWX_cur_buf[j, k] = A_buf[j, k] - S_total[j, k]
                end

                ls = _log_saturated_likelihood(family, y, weights, scale_est)
                reml_old = _conditional_reml(
                    log_sp, XtWX_cur_buf, beta, dev,
                    penalty, scale_est, n, p, edf_total, method,
                    control.gamma, ls
                )
                reml_new = _conditional_reml(
                    log_sp_new, XtWX_cur_buf, beta, dev,
                    penalty, scale_est, n, p, edf_total, method,
                    control.gamma, ls
                )

                if reml_new > reml_old + control.epsilon * abs(reml_old)
                    # REML worsened — reduce step via mult
                    for _halve in 1:4
                        efs_mult *= 0.5
                        log_sp_new = _efs_sp_update(
                            log_sp, beta, Ainv, penalty,
                            scale_est, efs_mult
                        )
                        reml_new = _conditional_reml(
                            log_sp_new, XtWX_cur_buf,
                            beta, dev, penalty, scale_est, n, p, edf_total,
                            method, control.gamma, ls
                        )
                        reml_new <= reml_old + control.epsilon * abs(reml_old) &&
                            break
                    end
                    max_change = maximum(abs.(log_sp_new .- log_sp))
                else
                    # Step succeeded — gradually restore mult toward 1
                    efs_mult = min(1.0, efs_mult * 2.0)
                end

                # Score-based convergence (mgcv's efsud): once the criterion
                # stops moving, declare convergence even if the smoothing
                # parameters still wander along a flat ridge — sp-change alone
                # can limit-cycle with the step multiplier.
                flat = abs(reml_new - reml_old) <
                    control.epsilon * (abs(reml_old) + 0.1)
                _flat_score_stop!(flat_score, flat, edf_total) &&
                    (max_change = 0.0)
            end
        end

        if control.trace
            println(
                "Outer iter $outer_iter: " *
                    "sp=[$(join([@sprintf("%.4f", exp(s)) for s in log_sp_new], ", "))]" *
                    ", edf=$(round(edf_total; digits = 2))" *
                    ", max_change=$(@sprintf("%.6f", max_change))"
            )
        end

        log_sp .= log_sp_new
        prev_result = result

        # Convergence check: smoothing parameter changes small
        if max_change < control.epsilon * 10
            outer_converged = true
            if control.trace
                println("Outer iteration converged at iteration $outer_iter")
            end
            break
        end
    end

    # Final solve with converged parameters
    penalty.sp .= log_sp
    total_penalty!(S_total, penalty, log_sp, p)
    if is_gaussian_identity
        final_result = pirls_gaussian(
            X, y, S_total, XtWX_cached, Xty_cached;
            weights = weights
        )
    else
        final_result = pirls(
            X, y, S_total, family, link;
            weights = weights, offset = offset,
            start = prev_result === nothing ? start : prev_result.coefficients,
            control = control
        )
    end

    # A fit whose score went flat before `outer_maxit` ran out has converged in the
    # criterion, which is what the first flat step used to report.
    outer_converged |= flat_score.first_flat > 0
    return log_sp, final_result, outer_converged, outer_iters
end

# ============================================================================
# Direct GCV/UBRE optimization
# ============================================================================

"""
    _outer_iteration_criterion(X, y, penalty, family, link, method, weights,
                               control)

Optimize log smoothing parameters by direct minimization of the GCV or UBRE
criterion. Each criterion evaluation refits P-IRLS to convergence at the
trial smoothing parameters (mgcv-style outer optimization), so the criterion
genuinely depends on `log_sp`. Nelder–Mead avoids needing criterion
derivatives through the P-IRLS fixed point.
"""
function _outer_iteration_criterion(
        X::Matrix{Float64}, y::Vector{Float64},
        penalty::PenaltySetup,
        family::UnivariateDistribution, link::GLM.Link,
        method::Symbol,
        weights::Vector{Float64},
        offset::Vector{Float64},
        start::Union{Vector{Float64}, Nothing},
        control::GamControl;
        nei::Union{NeighbourhoodStructure, Nothing} = nothing
    )

    n, p = size(X)
    gamma = control.gamma
    # `:NCV` defaults to leave-one-out, matching mgcv's default `nei`.
    nei_use = method == :NCV ?
        (nei === nothing ? loo_neighbourhoods(n) : nei) : nei

    # Only free (non user-fixed) smoothing parameters are optimized
    free_idx = findall(.!penalty.fixed)
    n_sp = length(free_idx)

    has_offset = any(!=(0.0), offset)
    is_gaussian_identity = family isa Normal && link isa GLM.IdentityLink &&
        !has_offset
    XtWX_cached = nothing
    Xty_cached = nothing
    if is_gaussian_identity
        XtWX_cached = X' * Diagonal(weights) * X
        Xty_cached = X' * (weights .* y)
    end

    S_total = zeros(p, p)
    best_score = Ref(Inf)
    best_sp = Ref(copy(penalty.sp))
    prev_coef = Ref{Union{Nothing, Vector{Float64}}}(start)

    function crit(log_sp_free)
        lsp = copy(penalty.sp)
        lsp[free_idx] .= clamp.(log_sp_free, -LOG_SP_BOUND, LOG_SP_BOUND)
        total_penalty!(S_total, penalty, lsp, p)
        result = if is_gaussian_identity
            pirls_gaussian(
                X, y, S_total, XtWX_cached, Xty_cached;
                weights = weights
            )
        else
            pirls(
                X, y, S_total, family, link;
                weights = weights, offset = offset, start = prev_coef[],
                control = control
            )
        end
        edf = sum(result.edf_vec)
        dev = result.deviance
        score = if method == :GCV
            n * dev / max(n - gamma * edf, 1.0e-3)^2
        elseif method == :NCV
            # Neighbourhood cross validation: deviance of the held-out points
            # at their cross-validated means. Unlike GCV/UBRE this does not
            # read off `edf`; it needs the fit itself, because each fold is a
            # Newton step away from it (see src/ncv.jl).
            first(
                ncv_score(
                    X, y, result.coefficients, result.linear_predictor,
                    family, link, S_total, weights, offset, nei_use; gamma = gamma
                )
            )
        else  # :UBRE with known scale σ² = 1
            dev / n + 2 * gamma * edf / n - 1.0
        end
        if score < best_score[]
            best_score[] = score
            best_sp[] = copy(lsp)
        end
        prev_coef[] = result.coefficients
        return score
    end

    # NCV supplies an analytic gradient (see `ncv_score_grad`), so it is
    # optimized by BFGS rather than by the simplex. GCV/UBRE have no gradient
    # here and stay derivative-free.
    function crit_grad(log_sp_free)
        lsp = copy(penalty.sp)
        lsp[free_idx] .= clamp.(log_sp_free, -LOG_SP_BOUND, LOG_SP_BOUND)
        total_penalty!(S_total, penalty, lsp, p)
        result = if is_gaussian_identity
            pirls_gaussian(
                X, y, S_total, XtWX_cached, Xty_cached;
                weights = weights
            )
        else
            pirls(
                X, y, S_total, family, link;
                weights = weights, offset = offset, start = prev_coef[],
                control = control
            )
        end
        score, grad_all, _ = ncv_score_grad(
            X, y, result.coefficients,
            result.linear_predictor, family, link, penalty, lsp, S_total,
            weights, offset, nei_use; gamma = gamma
        )
        if score < best_score[]
            best_score[] = score
            best_sp[] = copy(lsp)
        end
        prev_coef[] = result.coefficients
        return (score, grad_all[free_idx])
    end

    if method == :NCV
        _bfgs_sp!(
            crit_grad, clamp.(penalty.sp[free_idx], -12.0, 12.0);
            maxit = 100, gtol = 1.0e-7
        )
    else
        _nelder_mead!(
            crit, clamp.(penalty.sp[free_idx], -12.0, 12.0);
            maxit = 200 * n_sp, ftol = 1.0e-9
        )
    end

    penalty.sp .= best_sp[]
    total_penalty!(S_total, penalty, penalty.sp, p)
    final_result = if is_gaussian_identity
        pirls_gaussian(
            X, y, S_total, XtWX_cached, Xty_cached;
            weights = weights
        )
    else
        pirls(
            X, y, S_total, family, link;
            weights = weights, offset = offset, start = prev_coef[],
            control = control
        )
    end
    if control.trace
        println(
            "$(method) optimization: score=$(best_score[]), " *
                "sp=[$(join([@sprintf("%.4f", exp(s)) for s in penalty.sp], ", "))]"
        )
    end
    return copy(penalty.sp), final_result, isfinite(best_score[]), 0
end

"""
    _nelder_mead!(f, x0; maxit, ftol, step)

Minimal Nelder–Mead simplex minimizer (no derivative information).
Returns the best point found. Used for direct GCV/UBRE optimization, where
each evaluation involves a P-IRLS refit, so the dimension is small.
"""
function _nelder_mead!(
        f, x0::Vector{Float64};
        maxit::Int = 500, ftol::Float64 = 1.0e-9, step::Float64 = 1.0
    )

    n = length(x0)
    n == 0 && return x0
    pts = [copy(x0)]
    for i in 1:n
        xi = copy(x0)
        xi[i] += step
        push!(pts, xi)
    end
    fv = [f(x) for x in pts]
    alpha, gam_e, rho, sigma = 1.0, 2.0, 0.5, 0.5

    for _ in 1:maxit
        ord = sortperm(fv)
        pts = pts[ord]
        fv = fv[ord]

        if abs(fv[end] - fv[1]) <= ftol * (abs(fv[1]) + ftol)
            break
        end

        centroid = sum(pts[1:n]) ./ n
        xr = centroid .+ alpha .* (centroid .- pts[end])
        fr = f(xr)
        if fr < fv[1]
            xe = centroid .+ gam_e .* (centroid .- pts[end])
            fe = f(xe)
            if fe < fr
                pts[end], fv[end] = xe, fe
            else
                pts[end], fv[end] = xr, fr
            end
        elseif fr < fv[n]
            pts[end], fv[end] = xr, fr
        else
            xc = centroid .+ rho .* (pts[end] .- centroid)
            fc = f(xc)
            if fc < fv[end]
                pts[end], fv[end] = xc, fc
            else
                for i in 2:(n + 1)
                    pts[i] = pts[1] .+ sigma .* (pts[i] .- pts[1])
                    fv[i] = f(pts[i])
                end
            end
        end
    end
    ord = sortperm(fv)
    return pts[ord[1]]
end

# ============================================================================
# EFS helper functions
# ============================================================================

"""
    _efs_sp_update(log_sp, beta, Ainv, penalty, scale_est, mult)

Compute the EFS smoothing parameter update (Wood & Fasiolo 2017, eq. 5).
Returns new `log_sp` vector. `mult` scales the step in log-space (1.0 = full).
"""
function _efs_sp_update(
        log_sp::Vector{Float64}, beta::Vector{Float64},
        Ainv::Matrix{Float64}, penalty::PenaltySetup,
        scale_est::Float64, mult::Float64
    )

    log_sp_new = copy(log_sp)
    sp_idx = 1
    for block in penalty.blocks
        # The EFS numerator needs λⱼ·∂log|S_λ|₊/∂λⱼ = λⱼ·tr(S_λ⁺ Sⱼ).
        # For a single-penalty block this equals the penalty rank; for
        # multi-penalty blocks (tensor smooths) the per-penalty terms differ
        # and must sum to the block rank — using block.rank for each margin
        # systematically oversmooths.
        ldet_derivs = _block_logdet_derivs(block, view(log_sp, sp_idx:(sp_idx + length(block.S) - 1)))

        for (j, Si) in enumerate(block.S)
            if penalty.fixed[sp_idx]
                sp_idx += 1
                continue
            end
            λ = exp(log_sp[sp_idx])

            # Index by the sub-penalty's own extent, not the block width: a
            # factor-`by` penalty is L narrow copies at disjoint offsets, and
            # `dot(beta_block, Si, beta_block)` against a block-width view
            # raises `DimensionMismatch`. For a full-width penalty (every
            # block today) this range IS `block.start:block.stop`, so the
            # arithmetic is unchanged.
            idx = _sub_penalty_idx(block, j)
            beta_block = view(beta, idx)
            Ainv_block = view(Ainv, idx, idx)

            bSb = dot(beta_block, Si, beta_block)
            # tr(A⁻¹S) = Σᵢⱼ A⁻¹ᵢⱼSᵢⱼ for symmetric S — O(k²), not O(k³)
            trVS = dot(Ainv_block, Si)

            a = ldet_derivs[j] / λ - trVS

            # Degeneracy threshold relative to ‖β_block‖² so the test is
            # invariant to the response scale (an absolute eps() floor
            # misfires when y — and hence β — lives on a tiny scale).
            bSb_floor = eps() * max(sum(abs2, beta_block), eps())
            if bSb <= bSb_floor || !isfinite(bSb)
                # β̂ (numerically) in the null space of Sⱼ: the REML optimum
                # sends λⱼ → ∞; take a bounded step toward the upper limit
                # (mgcv's efsud pushes to the boundary) instead of freezing.
                log_sp_new[sp_idx] = clamp(
                    log_sp[sp_idx] + 5.0 * mult,
                    -LOG_SP_BOUND, LOG_SP_BOUND
                )
            elseif a > 0
                r = scale_est * a / bSb
                log_sp_new[sp_idx] = clamp(
                    log_sp[sp_idx] + log(max(r, 1.0e-15)) * mult, -LOG_SP_BOUND, LOG_SP_BOUND
                )
            else
                # a ≤ 0: the update target is on the λⱼ → 0 boundary; take a
                # bounded downward step (the step-acceptance check in the
                # caller rejects it if the criterion worsens).
                log_sp_new[sp_idx] = clamp(
                    log_sp[sp_idx] - 5.0 * mult,
                    -LOG_SP_BOUND, LOG_SP_BOUND
                )
            end

            sp_idx += 1
        end
    end
    return log_sp_new
end

"""
    _block_logdet_derivs(block, log_sp_block) -> Vector{Float64}

For one penalty block, return λⱼ·tr(S_λ⁺ Sⱼ) for each penalty Sⱼ, where
S_λ = Σⱼ λⱼSⱼ over the block and ⁺ is the Moore–Penrose pseudo-inverse.
These are the derivatives ∂log|S_λ|₊/∂log λⱼ and sum to rank(S_λ).
For single-penalty blocks this is just `[block.rank]` (no eigen needed).

Multi-penalty blocks delegate to `_stable_block_logdet_derivs`, which ports
mgcv's `gam.reparam`/`get_stableS` similarity transform. Forming
`S_λ = Σⱼ λⱼSⱼ` directly instead loses the sub-dominant components entirely
once the within-block λ ratio is large, giving 1.33 nats of error against mgcv
at a ratio of 1e16 and `NaN` by 1e24. Such ratios are ordinary when one tensor
marginal is driven toward linearity, and `select = true` pushes further.

A `_block_logdet_derivs_naive` doing exactly that was kept here for reference
and has been removed: it had no callers, its docstring wrongly claimed the
single-penalty path used it (that path returns above, before reaching it), and
it accumulated `S_block .+= exp(...) .* Si` over the block width — the same
shape that silently miscomputed for narrow sub-penalties elsewhere. Dead code
carrying a latent bug invites someone to trust it.
"""
function _block_logdet_derivs(block, log_sp_block)
    nS = length(block.S)
    nS == 1 && return [Float64(block.rank)]
    return _stable_block_logdet_derivs(block, log_sp_block)
end

"""
    _efs_reml_score(X, y, log_sp, penalty, family, link, weights,
                    pirls_result, method, scale_est, gamma, n, p)

Compute the REML score at given `log_sp`, using current PIRLS result for β, w.
Used for EFS step halving when XtWX is not cached.
"""
function _efs_reml_score(
        X::Matrix{Float64}, y::Vector{Float64},
        log_sp::Vector{Float64}, penalty::PenaltySetup,
        family::UnivariateDistribution, link::GLM.Link,
        weights::Vector{Float64}, pirls_result::PirlsResult,
        method::Symbol, scale_est::Float64, gamma::Float64,
        n::Int, p::Int
    )

    beta = pirls_result.coefficients
    w = pirls_result.working_weights
    dev = pirls_result.deviance
    edf_total = sum(pirls_result.edf_vec)

    XtWX = X' * Diagonal(w) * X
    ls = _log_saturated_likelihood(family, y, weights, scale_est)

    return _conditional_reml(
        log_sp, XtWX, beta, dev, penalty,
        scale_est, n, p, edf_total, method, gamma, ls
    )
end

# ============================================================================
# Extended family outer iteration
# ============================================================================

"""
    outer_iteration(X, y, smooths, penalty, family::ExtendedFamily;
                    method, weights, control)

Outer iteration for extended families. Uses EFS updates with
`pirls_extended` and periodic extra-parameter estimation.
"""
function outer_iteration(
        X::Matrix{Float64}, y::Vector{Float64},
        smooths::Vector{<:ConstructedSmooth},
        penalty::PenaltySetup,
        family::ExtendedFamily, link::GLM.Link;
        method::Symbol = :REML,
        weights::Vector{Float64} = ones(length(y)),
        offset::Vector{Float64} = zeros(length(y)),
        control::GamControl = gam_control(),
        start::Union{Vector{Float64}, Nothing} = nothing,
        Ain = nothing,
        bin = nothing,
        Aeq = nothing,
        beq = nothing
    )

    n, p = size(X)
    n_sp = length(penalty.sp)

    if method == :GCV || method == :UBRE || method == :NCV
        throw(
            ArgumentError(
                "Extended families support method = :REML or :ML only " *
                    "(got :$method)"
            )
        )
    end

    if n_sp == 0 || all(penalty.fixed)
        S_total = total_penalty(penalty, penalty.sp, p)
        result = pirls_extended(
            X, y, S_total, family, link;
            weights = weights, offset = offset, start = start, control = control,
            Ain = Ain, bin = bin, Aeq = Aeq, beq = beq
        )
        # With no free smoothing parameters there is no outer EFS loop to
        # alternate with, so converge the family's extra parameter (NB θ,
        # Tweedie p, Beta φ) here by alternating refits — pirls_extended's
        # internal updates alone leave it under-converged.
        if _has_extra_param(family)
            # Refit first, then compare: pirls_extended re-estimates the
            # extra parameter internally given the refreshed fit, so each
            # cycle alternates β̂ and θ̂ until θ̂ is stationary across cycles.
            for _ in 1:10
                theta_old = _extra_param_value(family)
                result = pirls_extended(
                    X, y, S_total, family, link;
                    weights = weights, offset = offset,
                    start = result.coefficients, control = control,
                    Ain = Ain, bin = bin, Aeq = Aeq, beq = beq
                )
                abs(_extra_param_value(family) - theta_old) <=
                    1.0e-4 * (abs(theta_old) + 1.0e-8) && break
            end
        end
        return penalty.sp, result, true, 0
    end

    log_sp = copy(penalty.sp)
    prev_result = nothing
    prev_dev = Inf
    outer_converged = false
    outer_iters = 0
    Xw_buf = similar(X)
    A_buf = zeros(p, p)
    A_buf_copy = zeros(p, p)
    Ainv_buf = zeros(p, p)
    S_total = zeros(p, p)
    XtWX_cur_buf = zeros(p, p)
    efs_mult = 1.0

    flat_score = _FlatScore()
    for outer_iter in 1:(control.outer_maxit)
        total_penalty!(S_total, penalty, log_sp, p)

        pirls_start = prev_result === nothing ? start : prev_result.coefficients
        result = pirls_extended(
            X, y, S_total, family, link;
            weights = weights, offset = offset, start = pirls_start, control = control,
            Ain = Ain, bin = bin, Aeq = Aeq, beq = beq
        )

        if !result.converged && control.trace
            @warn "P-IRLS did not converge at outer iteration $outer_iter"
        end

        outer_iters = outer_iter
        beta = result.coefficients
        w = result.working_weights
        dev = result.deviance
        edf_total = sum(result.edf_vec)
        if _needs_scale_estimate(family)
            scale_est = max(
                result.pearson / max(n - edf_total, 1.0),
                _scale_floor(y)
            )
        else
            scale_est = 1.0
        end

        # Build A = X'WX + S and compute Ainv for EFS
        _build_XtWX_plus_S!(A_buf, X, w, S_total, p, n, Xw_buf)
        copyto!(A_buf_copy, A_buf)
        A_chol = _protected_cholesky!(A_buf_copy)
        fill!(Ainv_buf, 0.0)
        @inbounds for i in 1:p
            Ainv_buf[i, i] = 1.0
        end
        ldiv!(A_chol, Ainv_buf)
        Ainv = Ainv_buf

        # EFS update
        log_sp_new = _efs_sp_update(
            log_sp, beta, Ainv, penalty,
            scale_est, efs_mult
        )
        max_change = maximum(abs.(log_sp_new .- log_sp))

        # Step halving via the conditional REML criterion (β, W held fixed),
        # as in the standard-family path: each halved step is re-checked, and
        # halving stops as soon as the criterion no longer worsens.
        # (ls = 0: extended-family deviance is already −2(ll − ll_sat).)
        if outer_iter > 1 && max_change > control.epsilon
            @inbounds for j in 1:p, k in 1:p
                XtWX_cur_buf[j, k] = A_buf[j, k] - S_total[j, k]
            end
            reml_old = _conditional_reml(
                log_sp, XtWX_cur_buf, beta, dev,
                penalty, scale_est, n, p, edf_total, method,
                control.gamma, 0.0
            )
            reml_new = _conditional_reml(
                log_sp_new, XtWX_cur_buf, beta, dev,
                penalty, scale_est, n, p, edf_total, method,
                control.gamma, 0.0
            )

            if reml_new > reml_old + control.epsilon * abs(reml_old)
                for _halve in 1:4
                    efs_mult *= 0.5
                    log_sp_new = _efs_sp_update(
                        log_sp, beta, Ainv, penalty,
                        scale_est, efs_mult
                    )
                    reml_new = _conditional_reml(
                        log_sp_new, XtWX_cur_buf,
                        beta, dev, penalty, scale_est, n, p, edf_total,
                        method, control.gamma, 0.0
                    )
                    reml_new <= reml_old + control.epsilon * abs(reml_old) &&
                        break
                end
                max_change = maximum(abs.(log_sp_new .- log_sp))
            else
                efs_mult = min(1.0, efs_mult * 2.0)
            end

            # Score-based convergence, matching the standard-family path.
            flat = abs(reml_new - reml_old) <
                control.epsilon * (abs(reml_old) + 0.1)
            _flat_score_stop!(flat_score, flat, edf_total) && (max_change = 0.0)
        end

        if control.trace
            println(
                "Outer iter $outer_iter: " *
                    "sp=[$(join([@sprintf("%.4f", exp(s)) for s in log_sp_new], ", "))]" *
                    ", edf=$(round(edf_total; digits = 2))" *
                    ", max_change=$(@sprintf("%.6f", max_change))"
            )
        end

        log_sp .= log_sp_new
        prev_dev_change = abs(dev - prev_dev)
        prev_result = result
        prev_dev = dev

        # Update extra parameter after each outer iteration
        if _has_extra_param(family)
            estimate_theta!(family, y, result.fitted_values, weights, scale_est)
        end

        # Convergence: SP change small OR deviance change negligible (stable fit)
        sp_converged = max_change < control.epsilon * 10
        dev_converged = outer_iter > 3 && max_change < 1.0e-4 &&
            prev_dev_change < control.epsilon * abs(dev)
        if sp_converged || dev_converged
            outer_converged = true
            if control.trace
                println("Outer iteration converged at iteration $outer_iter")
            end
            break
        end
    end

    # Final P-IRLS with converged parameters
    penalty.sp .= log_sp
    total_penalty!(S_total, penalty, log_sp, p)
    final_result = pirls_extended(
        X, y, S_total, family, link;
        weights = weights, offset = offset,
        start = prev_result === nothing ? start : prev_result.coefficients,
        control = control,
        Ain = Ain, bin = bin, Aeq = Aeq, beq = beq
    )

    # A fit whose score went flat before `outer_maxit` ran out has converged in the
    # criterion, which is what the first flat step used to report.
    outer_converged |= flat_score.first_flat > 0
    return log_sp, final_result, outer_converged, outer_iters
end

# ============================================================================
# Newton + autodiff smoothing parameter update
# ============================================================================

"""
    _protected_cholesky_any(A) -> Cholesky

Type-generic (ForwardDiff-compatible) counterpart of
[`_protected_cholesky!`](@ref): Cholesky with an escalating ridge fallback
for numerically indefinite `A` (e.g. saturated fits at λ boundaries).
"""
function _protected_cholesky_any(A::AbstractMatrix)
    try
        return cholesky(Symmetric(A))
    catch e
        e isa LinearAlgebra.PosDefException || rethrow()
    end
    p = size(A, 1)
    ridge = max(tr(A) / p, one(eltype(A))) * 1.0e-10
    for _ in 1:8
        try
            return cholesky(Symmetric(A + ridge * I))
        catch e
            e isa LinearAlgebra.PosDefException || rethrow()
            ridge *= 100.0
        end
    end
    throw(LinearAlgebra.PosDefException(1))
end

"""
    _conditional_reml(log_sp, XtWX, beta, dev, penalty, scale_est, n, p,
                      edf_total, method, gamma, ls)

Compute the conditional REML score as a function of `log_sp` only, holding
β, w, and deviance fixed at their current PIRLS values. This makes the
function differentiable via ForwardDiff w.r.t. `log_sp`.

`ls` is the precomputed log saturated likelihood (constant w.r.t. log_sp).
"""
function _conditional_reml(
        log_sp::AbstractVector, XtWX::Matrix{Float64},
        beta::Vector{Float64}, dev::Float64,
        penalty::PenaltySetup, scale_est::Float64,
        n::Int, p::Int, edf_total::Float64,
        method::Symbol, gamma::Float64, ls::Float64
    )

    T = eltype(log_sp)
    S_total = total_penalty(penalty, log_sp, p)

    # A = X'WX + S (XtWX is Float64, S_total may be Dual)
    A = zeros(T, p, p)
    @inbounds for j in 1:p, k in 1:p
        A[j, k] = XtWX[j, k] + S_total[j, k]
    end

    A_chol = _protected_cholesky_any(A)
    log_det_A = logdet(A_chol)

    # Log pseudo-determinant of penalty
    log_det_S = _log_penalty_det(penalty, log_sp)

    # Null space dimension of the total penalty over ALL p coefficients
    # (unpenalized parametric terms included, as in mgcv)
    Mp = p - sum(b.rank for b in penalty.blocks; init = 0)

    # Penalized deviance
    penalty_contrib = zero(T)
    @inbounds for i in eachindex(beta)
        for j in eachindex(beta)
            penalty_contrib += beta[i] * S_total[i, j] * beta[j]
        end
    end
    Dp = dev + penalty_contrib

    if method == :GCV
        denom = n - gamma * edf_total
        # edf ≥ n/γ leaves the criterion undefined: return Inf so the
        # candidate step is rejected instead of dividing by ~0.
        denom <= 0 && return T(Inf)
        return T(n * dev / denom^2)
    end

    # REML/ML score (ls is constant w.r.t. log_sp, precomputed by caller)
    if method == :REML
        return (Dp / (2 * scale_est) - ls) / gamma +
            T(0.5) * log_det_A - T(0.5) * log_det_S -
            T(0.5) * Mp * (log(T(2π) * scale_est) - log(T(gamma)))
    else  # :ML
        return (Dp / (2 * scale_est) - ls) / gamma +
            T(0.5) * log_det_A - T(0.5) * log_det_S
    end
end

"""
    _newton_sp_update(log_sp, X, beta, w, dev, penalty, family, method,
                      scale_est, n, p, edf_total, weights, control)

Newton step on log smoothing parameters using ForwardDiff for the Hessian.
Returns `(log_sp_new, max_change, score_change)`, where `score_change` is how
much the *conditional* score moved over the accepted step — the caller needs it
to recognise a flat ridge, see `outer_iteration`.
"""
function _newton_sp_update(
        log_sp::Vector{Float64},
        X::Matrix{Float64}, beta::Vector{Float64},
        w::Vector{Float64}, dev::Float64,
        penalty::PenaltySetup,
        family, method::Symbol, scale_est::Float64,
        n::Int, p::Int, edf_total::Float64,
        y::Vector{Float64},
        weights::Vector{Float64}, control::GamControl
    )

    n_sp = length(log_sp)
    gamma = control.gamma
    free = findall(!, penalty.fixed)
    isempty(free) && return copy(log_sp), 0.0, 0.0

    # Precompute XtWX (constant w.r.t. log_sp since w is fixed)
    XtWX = X' * Diagonal(w) * X

    # Precompute log saturated likelihood (constant w.r.t. log_sp)
    # For ExtendedFamily: deviance already = -2(ll - ls), so ls contribution
    # is implicit. Set ls=0 and use dev/2 as the likelihood contribution.
    ls = family isa ExtendedFamily ? 0.0 :
        _log_saturated_likelihood(family, y, weights, scale_est)

    # Compute gradient and Hessian via ForwardDiff
    reml_fn = lsp -> _conditional_reml(
        lsp, XtWX, beta, dev, penalty,
        scale_est, n, p, edf_total, method, gamma, ls
    )

    grad = ForwardDiff.gradient(reml_fn, log_sp)
    hess = ForwardDiff.hessian(reml_fn, log_sp)

    # Stabilize Hessian: eigendecompose and flip negative eigenvalues
    # (same approach as mgcv's fast.REML.fit Newton step)
    eh = eigen(Symmetric(hess[free, free]))
    ev = copy(eh.values)
    min_ev = maximum(abs.(ev)) * 1.0e-6
    @inbounds for i in eachindex(ev)
        ev[i] = max(abs(ev[i]), min_ev)
    end

    # Newton step: Δρ = -H⁻¹ g
    step = zeros(n_sp)
    step[free] = -(eh.vectors * Diagonal(1.0 ./ ev) * eh.vectors') * grad[free]
    step .= clamp.(step, -5.0, 5.0)

    # Bounds constrain optimization, not user-fixed values.
    log_sp_new = ifelse.(
        penalty.fixed, log_sp,
        clamp.(log_sp .+ step, -LOG_SP_BOUND, LOG_SP_BOUND)
    )

    # Step halving if score increases
    cur_score = reml_fn(log_sp)
    trial_score = reml_fn(log_sp_new)
    for _ in 1:30
        trial_score <= cur_score && break
        step .*= 0.5
        log_sp_new .= ifelse.(
            penalty.fixed, log_sp,
            clamp.(log_sp .+ step, -LOG_SP_BOUND, LOG_SP_BOUND)
        )
        trial_score = reml_fn(log_sp_new)
    end

    max_change = maximum(abs.(log_sp_new .- log_sp))
    # Relative movement of the objective over the accepted step. `cur_score` is
    # the same conditional score the EFS branch compares, so the two optimizers
    # apply the identical convergence rule.
    score_change = abs(trial_score - cur_score) /
        (abs(cur_score) + 0.1)
    return log_sp_new, max_change, score_change
end


"""
    _bfgs_sp!(fg, x0; maxit = 100, gtol = 1e-7, ftol = 1e-10) -> (x, fval, ok)

BFGS with backtracking line search, for smoothness-parameter criteria that
supply an analytic gradient (currently `:NCV`).

`fg(x)` returns `(value, gradient)`. Falls back gracefully: a non-finite value
or gradient, or a line search that cannot find descent, stops the iteration and
returns the best point seen rather than throwing — the caller then keeps
whatever `sp` gave the lowest criterion, exactly as the derivative-free path
does.

This exists because NCV's criterion is expensive (a P-IRLS refit plus an
`O(p²)` solve per fold per evaluation), so halving the number of evaluations
is worth more here than the simplicity of a simplex method.
"""
function _bfgs_sp!(
        fg, x0::Vector{Float64};
        maxit::Int = 100, gtol::Float64 = 1.0e-7, ftol::Float64 = 1.0e-10
    )

    n = length(x0)
    n == 0 && return (x0, first(fg(x0)), true)
    x = copy(x0)
    f, g = fg(x)
    (isfinite(f) && all(isfinite, g)) || return (x, f, false)
    Hinv = Matrix{Float64}(I, n, n)
    best_x = copy(x)
    best_f = f
    ok = false

    for _ in 1:maxit
        if maximum(abs, g) < gtol
            ok = true
            break
        end
        pdir = -(Hinv * g)
        # Guard against a bad inverse-Hessian estimate: fall back to steepest
        # descent if the quasi-Newton direction is not a descent direction.
        gp = dot(g, pdir)
        if !(gp < 0) || !all(isfinite, pdir)
            pdir = -g
            gp = dot(g, pdir)
            fill!(Hinv, 0.0)
            for i in 1:n
                Hinv[i, i] = 1.0
            end
        end
        # Cap the step so a single iteration cannot leap across the whole
        # smoothing-parameter range; log-sp moves of more than a few units are
        # never productive and often land outside the fitted region.
        nrm = sqrt(sum(abs2, pdir))
        if nrm > 5.0
            pdir .*= 5.0 / nrm
            gp = dot(g, pdir)
        end

        step = 1.0
        fnew = f
        gnew = g
        found = false
        for _ in 1:25
            xt = x .+ step .* pdir
            ft, gt = fg(xt)
            if isfinite(ft) && ft <= f + 1.0e-4 * step * gp && all(isfinite, gt)
                fnew, gnew = ft, gt
                x .= xt
                found = true
                break
            end
            step *= 0.5
        end
        found || break

        s = step .* pdir
        yv = gnew .- g
        sy = dot(s, yv)
        if sy > 1.0e-12
            rho = 1.0 / sy
            Hy = Hinv * yv
            yHy = dot(yv, Hy)
            for i in 1:n, j in 1:n
                Hinv[i, j] += rho * (
                    (1.0 + rho * yHy) * s[i] * s[j] -
                        (Hy[i] * s[j] + s[i] * Hy[j])
                )
            end
        end

        df = abs(f - fnew)
        f, g = fnew, gnew
        if f < best_f
            best_f = f
            copyto!(best_x, x)
        end
        if df < ftol * max(abs(f), 1.0)
            ok = true
            break
        end
    end
    return (best_x, best_f, ok)
end
