# Penalty setup and reparameterization
#
# Builds the block-diagonal penalty structure from a list of smooth terms.
# Equivalent to mgcv's Sl.setup and gam.reparam.

"""
    _assign_smooth_indices!(smooths, n_parametric)

Assign `first_para`/`last_para` coefficient indices to each smooth, starting
after the parametric columns. Shared by `setup_gam` and `setup_penalties` so
the index logic lives in one place.
"""
function _assign_smooth_indices!(smooths::Vector{<:ConstructedSmooth}, n_parametric::Int)
    p_start = n_parametric + 1
    for sm in smooths
        k = size(sm.X, 2)
        sm.first_para = p_start
        sm.last_para = p_start + k - 1
        p_start += k
    end
    return p_start - 1
end

"""
    setup_penalties(smooths::Vector{<:ConstructedSmooth}, n_parametric::Int)

Build the [`PenaltySetup`](@ref) for a list of constructed smooth terms.
Assigns parameter indices and creates block structure.

Honors the per-smooth options from `s()`:
- `fx=true` — the smooth is left unpenalized (no penalty block is created).
- `sp=` — the smoothing parameter is fixed at the supplied value for every
  penalty of the smooth and excluded from optimization.
- `id=` — shared smoothing parameters are not yet supported and error.

# Arguments
- `smooths`: constructed smooth terms
- `n_parametric`: number of parametric coefficients (including intercept)
"""
function setup_penalties(
        smooths::Vector{<:ConstructedSmooth}, n_parametric::Int;
        select::Bool = false
    )
    blocks = PenaltyBlock[]
    sp_all = Float64[]
    fixed_all = Bool[]

    _assign_smooth_indices!(smooths, n_parametric)

    for sm in smooths
        k = size(sm.X, 2)
        p_start = sm.first_para

        if sm.spec.id !== nothing
            throw(
                ArgumentError(
                    "id= (shared smoothing parameters) is not yet supported; " *
                        "remove id from $(sm.spec.label)"
                )
            )
        end

        # fx=true: fixed-df smooth — no penalty at all (mgcv's fx=TRUE)
        if sm.spec.fx
            continue
        end

        S_list = copy(sm.S)
        block_rank = sm.rank
        # Narrow factor-`by` storage: forward the smooth's per-sub-penalty
        # offsets into the PenaltyBlock rather than materialising I_L ⊗ S_k.
        # Empty means all block-width (the common case).
        S_offs = isempty(sm.S_offsets) ? Int[] : copy(sm.S_offsets)

        # select=TRUE (Marra & Wood 2011): append a penalty on the null space
        # of the existing penalties so the unpenalized part of each smooth
        # (the linear/polynomial null space) can be shrunk to zero, giving
        # automatic term selection. Skip if the smooth is already full-rank
        # penalized (e.g. random effects, or ts/cs which carry their own
        # shrinkage penalty).
        if select
            S_null = _null_space_penalty(
                S_list, k;
                offsets = isempty(S_offs) ? nothing : S_offs
            )
            if S_null !== nothing
                push!(S_list, S_null)
                block_rank = k  # combined penalty is now full rank
                # The null-space penalty is block-width (offset 0), so a block
                # that was all-narrow now mixes widths — exactly the shape
                # `_block_width_penalties` exists for.
                isempty(S_offs) || push!(S_offs, 0)
            end
        end

        # No component square roots are built here. They used to be, at a
        # tolerance of `eps()*λmax`, but nothing ever read them: the criterion
        # path derives its own in `_stable_penalty_factor` (reml.jl) at mgcv's
        # `eps^0.8`, which reproduces mgcv's per-penalty rank vector exactly
        # (adaptive k=40 m=8: [8,15,23,30,30,23,15,8], matching `object$rank`).
        # The dead eigen-per-penalty cost 1.6 ms per call on that smooth.
        block = isempty(S_offs) ?
            PenaltyBlock(S_list, block_rank, p_start, p_start + k - 1) :
            PenaltyBlock(S_list, block_rank, p_start, p_start + k - 1, S_offs)
        push!(blocks, block)

        # Initial smoothing parameters (log scale) — one per penalty matrix.
        # A scalar sp= fixes every penalty of the smooth at that value; a
        # vector fixes them individually, one entry per penalty, which is how
        # mgcv's per-penalty sp vector transfers for multi-penalty smooths
        # (bs=:ad, t2, bs=:fs).
        #
        # The length check lives here rather than in the s()/te() constructors
        # because the penalty count is only known once the basis has been
        # built against data: an adaptive smooth's sub-penalty count depends
        # on k and m, fs's on the marginal null-space dimension, t2's on the
        # marginal block structure. Positivity was already checked at
        # construction by `_normalize_sp`.
        sp_fixed = sm.spec.sp
        if sp_fixed isa AbstractVector && length(sp_fixed) != length(S_list)
            throw(
                ArgumentError(
                    "sp= has $(length(sp_fixed)) entries but $(sm.spec.label) has " *
                        "$(length(S_list)) $(length(S_list) == 1 ? "penalty" : "penalties"). " *
                        "Pass one entry per penalty, or a scalar to fix them all at " *
                        "the same value."
                )
            )
        end
        for (j, _) in enumerate(S_list)
            if sp_fixed === nothing
                push!(sp_all, 0.0)  # log(1.0) = 0, will be optimized
                push!(fixed_all, false)
            else
                spj = sp_fixed isa AbstractVector ? sp_fixed[j] : sp_fixed
                spj > 0 || throw(
                    ArgumentError(
                        "sp= must be positive for $(sm.spec.label), got $spj"
                    )
                )
                push!(sp_all, log(spj))
                push!(fixed_all, true)
            end
        end
    end

    return PenaltySetup(blocks, sp_all, BitVector(fixed_all))
end

"""
    _null_space_penalty(S_list, k) -> Union{Matrix{Float64}, Nothing}

Build the null-space penalty for `select=TRUE` (Marra & Wood 2011). Given a
smooth's existing penalty matrices, find the null space of their sum (the
directions left unpenalized — typically the linear/polynomial part of the
smooth) and return the projection onto that null space, scaled to the same
order of magnitude as the existing penalty so the two smoothing parameters
are comparable. Returns `nothing` if there is no null space to penalize.
"""
function _null_space_penalty(
        S_list::Vector{Matrix{Float64}}, k::Int;
        offsets::Union{Nothing, Vector{Int}} = nothing
    )
    isempty(S_list) && return nothing
    S_sum = zeros(k, k)
    for (i, Si) in enumerate(S_list)
        m = size(Si, 1)
        if offsets === nothing || m == k
            S_sum .+= Si
        else
            # Narrow sub-penalty: accumulate at its offset. Same entries as
            # widening first — the padding is zeros — without the O(k²) copy.
            off = offsets[i]
            @views S_sum[(off + 1):(off + m), (off + 1):(off + m)] .+= Si
        end
    end
    eg = eigen(Symmetric(S_sum))
    maxev = maximum(abs, eg.values)
    maxev <= 0 && return nothing
    tol = maxev * sqrt(eps())
    null_idx = findall(<=(tol), eg.values)
    isempty(null_idx) && return nothing
    length(null_idx) == k && return nothing  # nothing is penalized — skip

    U0 = eg.vectors[:, null_idx]
    S_null = U0 * U0'                       # rank = length(null_idx), eigvals in {0,1}
    # Scale to the mean nonzero eigenvalue of the existing penalty so the
    # initial smoothing parameters are on a comparable footing.
    pos = eg.values[eg.values .> tol]
    scale = isempty(pos) ? 1.0 : sum(pos) / length(pos)
    S_null .*= scale
    return Symmetric(S_null) |> Matrix
end

"""
    _initial_sp(X, penalty)

Compute initial smoothing parameters using mgcv's heuristic (R's initial.sp):
adjust sp so that mean(diag(X'X) / (diag(X'X) + diag(Σ sp·S))) ≈ 0.4.
"""
function _initial_sp(X::Matrix{Float64}, penalty::PenaltySetup)
    n_sp = length(penalty.sp)
    if n_sp == 0
        return
    end
    p = size(X, 2)
    ldxx = vec(sum(X .^ 2; dims = 1))  # diag(X'X)

    sp_init = zeros(n_sp)
    sp_idx = 1
    for block in penalty.blocks
        for (i_pen, Si) in enumerate(block.S)
            # Sub-penalty extent, not block width: `ind` below is derived from
            # `Si` and indexes `xx`, so a narrow penalty against a wide `xx`
            # would raise on the logical index.
            idx = _sub_penalty_idx(block, i_pen)
            ss = diag(Si)
            xx = ldxx[idx]
            # Use only truly penalized columns
            thresh = eps()^0.8 * maximum(abs.(Si))
            rs = vec(sum(abs.(Si); dims = 2))
            cs = vec(sum(abs.(Si); dims = 1))
            ds = abs.(diag(Si))
            ind = (rs .> thresh) .& (cs .> thresh) .& (ds .> thresh)
            if any(ind)
                sizeXX = mean(xx[ind])
                sizeS = mean(ss[ind])
                if sizeS > 0
                    sp_init[sp_idx] = sizeXX / sizeS
                else
                    sp_init[sp_idx] = 1.0
                end
            else
                sp_init[sp_idx] = 1.0
            end
            sp_idx += 1
        end
    end

    # Adjust so mean EDF ratio ≈ 0.4
    ldss = zeros(p)
    sp_idx = 1
    for block in penalty.blocks
        for (i_pen, Si) in enumerate(block.S)
            idx = _sub_penalty_idx(block, i_pen)
            ldss[idx] .+= sp_init[sp_idx] .* diag(Si)
            sp_idx += 1
        end
    end

    pen = ldss .> 0
    if any(pen .& (ldxx .> 0))
        xx_pen = ldxx[pen .& (ldxx .> 0)]
        ss_pen = ldss[pen .& (ldxx .> 0)]
        while mean(xx_pen ./ (xx_pen .+ ss_pen)) > 0.4
            sp_init .*= 10
            ss_pen .*= 10
        end
        while mean(xx_pen ./ (xx_pen .+ ss_pen)) < 0.4
            sp_init ./= 10
            ss_pen ./= 10
        end
    end

    # Store as log(sp); user-fixed smoothing parameters keep their values
    for i in 1:n_sp
        penalty.fixed[i] && continue
        penalty.sp[i] = log(max(sp_init[i], 1.0e-15))
    end
    return
end

"""
    total_penalty(penalty::PenaltySetup, log_sp, p::Int) -> Matrix

Compute the total penalty matrix Σ λ_j S_j given log smoothing parameters.
Accepts any numeric vector for `log_sp` (including ForwardDiff Dual types).

Each sub-penalty is accumulated over its own extent, `size(Si,1)`, placed at
`block.start + block.offsets[i]`. The bounds therefore come from the matrix
being read rather than from the block width, which is what lets the
`@inbounds` stand: `PenaltyBlock`'s constructor has already checked that every
sub-penalty fits inside its block at its offset. The `@inbounds` is worth
2.1-2.6x here (measured at block widths 20/40/120) and this runs on every EFS
iteration, so it is kept rather than traded for a per-element bounds check.
"""
function total_penalty(penalty::PenaltySetup, log_sp::AbstractVector, p::Int)
    T = promote_type(Float64, eltype(log_sp))
    S_total = zeros(T, p, p)
    sp_idx = 1

    for block in penalty.blocks
        for (i, Si) in enumerate(block.S)
            λ = exp(log_sp[sp_idx])
            base = block.start + block.offsets[i] - 1
            m = size(Si, 1)
            @inbounds for j in 1:m, k in 1:m
                S_total[base + j, base + k] += λ * Si[j, k]
            end
            sp_idx += 1
        end
    end
    return S_total
end

"""
    total_penalty!(S_total, penalty, log_sp, p) -> S_total

In-place version of [`total_penalty`](@ref) for Float64 smoothing parameters.
Zeroes `S_total` and accumulates Σ λ_j S_j into it, avoiding allocation.
See `total_penalty` for why the accumulation is bounded by `size(Si,1)` rather
than the block width.
"""
function total_penalty!(
        S_total::Matrix{Float64}, penalty::PenaltySetup,
        log_sp::Vector{Float64}, p::Int
    )
    fill!(S_total, 0.0)
    sp_idx = 1

    for block in penalty.blocks
        for (i, Si) in enumerate(block.S)
            λ = exp(log_sp[sp_idx])
            base = block.start + block.offsets[i] - 1
            m = size(Si, 1)
            @inbounds for j in 1:m, k in 1:m
                S_total[base + j, base + k] += λ * Si[j, k]
            end
            sp_idx += 1
        end
    end
    return S_total
end

"""
    penalty_edf(X, W, S_total; XtWX=nothing, A_chol=nothing) -> (edf_vec, hat_diag)

Compute effective degrees of freedom and hat matrix diagonal.
edf = trace(F) where F = (X'WX + S)^{-1} X'WX is the hat-like matrix.

Optionally accepts pre-computed `XtWX` and Cholesky of A=X'WX+S to avoid
redundant computation.
"""
function penalty_edf(
        X::Matrix{Float64}, W::Vector{Float64},
        S_total::Matrix{Float64};
        XtWX::Union{Matrix{Float64}, Nothing} = nothing,
        A_chol::Union{Cholesky, Nothing} = nothing
    )
    p = size(X, 2)
    n = size(X, 1)

    if XtWX === nothing
        Xw_tmp = similar(X)
        @inbounds for i in 1:n
            sw = sqrt(W[i])
            for j in 1:p
                Xw_tmp[i, j] = X[i, j] * sw
            end
        end
        XtWX_local = zeros(p, p)
        BLAS.syrk!('U', 'T', 1.0, Xw_tmp, 0.0, XtWX_local)
        @inbounds for j in 1:p
            for k in (j + 1):p
                XtWX_local[k, j] = XtWX_local[j, k]
            end
        end
    else
        XtWX_local = XtWX
    end

    if A_chol === nothing
        A = XtWX_local + S_total
        A_chol_local = cholesky(Symmetric(A))
    else
        A_chol_local = A_chol
    end

    # Shared with the other P-IRLS variants: `pirls_finalize` owns the
    # leverage identity h_i = w_i·x_i'A⁻¹x_i (and evaluates it in row chunks
    # rather than forming two full n×p temporaries).
    edf_vec, hat_diag, _ = pirls_finalize(X, W, XtWX_local, A_chol_local)

    return edf_vec, hat_diag
end

"""
    edf1_from_F(F) -> Vector{Float64}

Per-coefficient `edf1`, mgcv's bias-corrected effective degrees of freedom:

    edf1ᵢ = 2·Fᵢᵢ − (F²)ᵢᵢ,    F = (X'WX + S_λ)⁻¹ X'WX

`summary.gam` reports the per-smooth sums of this vector as the **Ref.df**
column, and uses them as the reference degrees of freedom of the smooth-term
hypothesis tests. Because `F` is not symmetric, `(F²)ᵢᵢ = Σⱼ Fᵢⱼ Fⱼᵢ` — which
is what mgcv's `rowSums(t(F) * F)` evaluates (mgcv `gam.fit3.post.proc`,
`edf1 <- 2 * edf - rowSums(t(F) * F)`).

`edf1 ≥ edf` always, with equality only for a wholly unpenalized or wholly
null term; it counts the smoothing-parameter selection against the model's
degrees of freedom in a way plain `tr(F)` does not.
"""
function edf1_from_F(F::AbstractMatrix{Float64})
    p = size(F, 1)
    e1 = Vector{Float64}(undef, p)
    @inbounds for i in 1:p
        s = 0.0
        for j in 1:p
            s += F[i, j] * F[j, i]
        end
        e1[i] = 2 * F[i, i] - s
    end
    return e1
end

"""
    smooth_edf(edf_vec, smooths) -> Vector{Float64}

Sum per-parameter EDF into per-smooth EDF.
"""
function smooth_edf(edf_vec::Vector{Float64}, smooths::Vector{<:ConstructedSmooth})
    edf_smooth = Float64[]
    for sm in smooths
        idx = sm.first_para:sm.last_para
        push!(edf_smooth, sum(edf_vec[idx]))
    end
    return edf_smooth
end
