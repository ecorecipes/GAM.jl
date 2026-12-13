# P-splines: B-spline basis with difference penalty — bs="ps"
#
# Based on Eilers & Marx (1996). Flexible smoothing with B-splines and penalties.
# The basis is a B-spline of given order, and the penalty is the squared
# d-th order difference of the coefficients.

"""
    _bspline_basis(x, knots, order) -> Matrix{Float64}

Evaluate B-spline basis functions of given `order` at points `x` using
the Cox-de Boor recursion.

`knots` should include the boundary knots repeated `order` times.
"""
function _bspline_basis(x::AbstractVector{<:Real}, knots::Vector{Float64}, order::Int)
    n = length(x)
    nk = length(knots)
    n_basis = nk - order
    n_basis >= 1 || throw(ArgumentError("Not enough knots for B-spline of order $order"))

    B = zeros(n, n_basis)

    # Ping-pong buffers for the Cox-de Boor recursion, allocated once per
    # call rather than once per row. This function backs every B-spline basis
    # in the package (ps/cps/bs/ad, SCAM, SCASM, ps-margin tensors, nested
    # outer bases) and runs during prediction as well as fitting, so the
    # per-row allocations were O(n·order) on every one of those paths.
    # They are locals, not module state, so the function stays reentrant.
    buf_a = zeros(nk - 1)
    buf_b = zeros(nk - 1)

    for i in 1:n
        xi = x[i]
        cur, nxt = buf_a, buf_b

        # Order 1 (piecewise constant)
        for j in 1:(nk - 1)
            if j == nk - 1
                cur[j] = (knots[j] <= xi <= knots[j + 1]) ? 1.0 : 0.0
            else
                cur[j] = (knots[j] <= xi < knots[j + 1]) ? 1.0 : 0.0
            end
        end

        # Recursion for higher orders. Level p writes entries 1:(nk-p) of
        # `nxt` while reading 1:(nk-p+1) of `cur` — exactly the range the
        # previous level filled — so stale values further along are never
        # read and the buffers need no clearing between rows.
        for p in 2:order
            for j in 1:(nk - p)
                denom1 = knots[j + p - 1] - knots[j]
                denom2 = knots[j + p] - knots[j + 1]
                t1 = denom1 > 0 ? (xi - knots[j]) / denom1 * cur[j] : 0.0
                t2 = denom2 > 0 ? (knots[j + p] - xi) / denom2 * cur[j + 1] : 0.0
                nxt[j] = t1 + t2
            end
            cur, nxt = nxt, cur
        end

        for j in 1:n_basis
            B[i, j] = cur[j]
        end
    end
    return B
end

"""
    _diff_penalty(k, d) -> Matrix{Float64}

Construct the d-th order difference penalty matrix D'D of size k × k.
D is the (k-d) × k finite difference matrix.
"""
function _diff_penalty(k::Int, d::Int)
    d >= 0 || throw(ArgumentError("penalty order d must be ≥ 0"))
    d < k || throw(ArgumentError("penalty order d=$d must be < k=$k"))

    # Start with identity
    D = Matrix{Float64}(I, k, k)

    # Apply differencing d times
    for _ in 1:d
        m = size(D, 1)
        D_new = zeros(m - 1, size(D, 2))
        for i in 1:(m - 1)
            D_new[i, :] .= D[i + 1, :] .- D[i, :]
        end
        D = D_new
    end

    return D' * D
end

"""
    _smooth_construct(::PSpline, spec, data, user_knots)

P-spline construction. Note that (as for `bs`, `ad`, `sc`, `scad`) the single
`m` argument couples the spline degree and the penalty order: the difference
penalty has order `m` and the B-spline degree is `m + 1` (order `m + 2`),
so `m = 2` gives a cubic spline with a second-order difference penalty.
mgcv's `bs="ps"` accepts a two-element `m` to decouple them; that is not
currently supported here.
"""
function _smooth_construct(
        ::PSpline, spec::SmoothSpec, data, user_knots;
        absorb_cons::Bool = true
    )
    length(spec.term_vars) == 1 ||
        throw(ArgumentError("P-splines only support 1d smooths"))
    var = spec.term_vars[1]
    x = Float64.(Tables.getcolumn(data, var))
    n = length(x)

    k = min(spec.k, n)
    m_order = spec.m === nothing ? 2 : spec.m  # difference penalty order
    spline_order = m_order + 2  # B-spline order (degree + 1), default = cubic

    # R's mgcv P-spline knot placement (smooth.construct.pspline.smooth.spec):
    # nk = k - m[2] + 1 evenly-spaced knots spanning the slightly extended
    # data range, then extend by m[2] = (spline_order-1) knots on each side.
    m2 = spline_order - 1  # = degree
    knot_vec = _bspline_knot_vector(x, k, m2; user_knots = user_knots)

    # B-spline basis
    X = _bspline_basis(x, knot_vec, spline_order)
    actual_k = size(X, 2)

    # Difference penalty
    S = _diff_penalty(actual_k, m_order)
    penalties = Matrix{Float64}[S]

    null_dim = m_order  # polynomials of degree < m_order are in null space
    pen_rank = actual_k - null_dim

    # `absorb_cons = false` returns the RAW basis, as mgcv's `smooth.construct`
    # does before `smoothCon` applies identifiability constraints. Used only by
    # `bs=:sz`, whose marginal must keep per-level constants in its span.
    if !absorb_cons
        return ConstructedSmooth(
            spec, X, penalties, knot_vec, null_dim, pen_rank,
            nothing, nothing, 0, 0,
            nothing, nothing, nothing,
            Int[],
        )
    end

    # Absorb constraints
    X_cons, S_cons, C, _ = absorb_constraints!(X, penalties)

    return ConstructedSmooth(
        spec, X_cons, S_cons,
        knot_vec,
        null_dim, pen_rank,
        C, nothing, 0, 0,
        nothing, nothing, nothing,
        Int[],
    )
end

function _smooth_construct(
        ::BSplineBasis, spec::SmoothSpec, data, user_knots;
        absorb_cons::Bool = true
    )
    # B-spline basis with integrated squared derivative penalty
    length(spec.term_vars) == 1 ||
        throw(ArgumentError("B-splines only support 1d smooths"))
    var = spec.term_vars[1]
    x = Float64.(Tables.getcolumn(data, var))
    n = length(x)

    k = min(spec.k, n)
    m_order = spec.m === nothing ? 2 : spec.m  # derivative penalty order
    spline_order = m_order + 2

    m2 = spline_order - 1
    knot_vec = _bspline_knot_vector(x, k, m2; user_knots = user_knots)

    X = _bspline_basis(x, knot_vec, spline_order)
    actual_k = size(X, 2)

    # Integrated squared derivative penalty via Gauss-Legendre quadrature
    S = _derivative_penalty(knot_vec, spline_order, m_order, actual_k)
    penalties = Matrix{Float64}[S]

    null_dim = m_order
    pen_rank = actual_k - null_dim

    # Raw basis for `bs=:sz` marginals; see the note in the PSpline path.
    if !absorb_cons
        return ConstructedSmooth(
            spec, X, penalties, knot_vec, null_dim, pen_rank,
            nothing, nothing, 0, 0,
            nothing, nothing, nothing,
            Int[],
        )
    end

    X_cons, S_cons, C, _ = absorb_constraints!(X, penalties)

    return ConstructedSmooth(
        spec, X_cons, S_cons,
        knot_vec,
        null_dim, pen_rank,
        C, nothing, 0, 0,
        nothing, nothing, nothing,
        Int[],
    )
end

"""
    _derivative_penalty(knots, order, deriv_order, n_basis) -> Matrix{Float64}

Compute the integrated squared derivative penalty for B-splines,
S[i,j] = ∫ B_i^(d)(x) B_j^(d)(x) dx, by midpoint-rule quadrature on a fine
grid. (The integrand is piecewise polynomial, so this is an approximation
to the exact banded penalty mgcv computes; the grid is fine enough that the
error is negligible relative to smoothing-parameter scales.)
"""
function _derivative_penalty(
        knots::Vector{Float64}, order::Int,
        deriv_order::Int, n_basis::Int
    )
    # Use a fine grid for numerical integration
    lo = knots[order]
    hi = knots[end - order + 1]
    n_quad = max(n_basis * 5, 100)
    h = (hi - lo) / n_quad

    S = zeros(n_basis, n_basis)

    # Evaluate d-th derivative of each B-spline at quadrature points
    # B-spline derivative: B_i^(d)(x) = (order-1) * [B_{i,order-1}(x)/(knots[i+order-1]-knots[i])
    #                                   - B_{i+1,order-1}(x)/(knots[i+order]-knots[i+1])]
    # Recursively apply d times to get d-th derivative, then use midpoint rule

    for q in 0:(n_quad - 1)
        x_mid = lo + (q + 0.5) * h
        # Compute d-th derivative basis at x_mid
        bd = _bspline_deriv_at(x_mid, knots, order, deriv_order, n_basis)
        S .+= h .* (bd * bd')
    end

    return Symmetric(S) |> Matrix
end

"""
Evaluate the deriv_order-th derivative of all n_basis B-splines at point x.
Uses the recursive derivative formula for B-splines.
"""
function _bspline_deriv_at(
        x::Float64, knots::Vector{Float64},
        order::Int, deriv_order::Int, n_basis::Int
    )
    if deriv_order == 0
        return vec(_bspline_basis([x], knots, order))
    end

    if deriv_order >= order
        return zeros(n_basis)
    end

    result = zeros(n_basis)
    lower = _bspline_deriv_at(x, knots, order - 1, deriv_order - 1, n_basis + 1)
    @inbounds for i in 1:n_basis
        denom1 = knots[i + order - 1] - knots[i]
        denom2 = knots[i + order] - knots[i + 1]
        term1 = denom1 > 0 ? (order - 1) * lower[i] / denom1 : 0.0
        term2 = denom2 > 0 ? (order - 1) * lower[i + 1] / denom2 : 0.0
        result[i] = term1 - term2
    end

    return result
end

"""
    _bspline_basis_extrap(x, knots, order) -> Matrix{Float64}

Evaluate the B-spline basis at `x`, extending it LINEARLY beyond the
support interval `[knots[order], knots[end - order + 1]]` using the basis
value and exact first derivative at the boundary (mgcv's
`Predict.matrix.pspline.smooth` behaviour). Inside the interval this is
identical to `_bspline_basis`.
"""
function _bspline_basis_extrap(
        x::AbstractVector{<:Real}, knots::Vector{Float64},
        order::Int
    )
    n = length(x)
    n_basis = length(knots) - order
    lo = knots[order]
    hi = knots[end - order + 1]

    in_range = [lo <= xi <= hi for xi in x]
    if all(in_range)
        return _bspline_basis(x, knots, order)
    end

    X = zeros(n, n_basis)
    idx_in = findall(in_range)
    if !isempty(idx_in)
        X[idx_in, :] .= _bspline_basis(x[idx_in], knots, order)
    end

    # Boundary values and exact first derivatives (evaluated just inside the
    # boundary so the correct interval's polynomial piece is used)
    b_lo = vec(_bspline_basis([lo], knots, order))
    b_hi = vec(_bspline_basis([hi], knots, order))
    d_lo = _bspline_deriv_at(lo, knots, order, 1, n_basis)
    d_hi = _bspline_deriv_at(prevfloat(hi), knots, order, 1, n_basis)

    @inbounds for i in 1:n
        in_range[i] && continue
        if x[i] < lo
            X[i, :] .= b_lo .+ (x[i] - lo) .* d_lo
        else
            X[i, :] .= b_hi .+ (x[i] - hi) .* d_hi
        end
    end
    return X
end

function _predict_matrix(
        ::Union{PSpline, BSplineBasis},
        smooth::ConstructedSmooth, newdata
    )
    var = smooth.spec.term_vars[1]
    x_new = Float64.(Tables.getcolumn(newdata, var))
    knots = smooth.knots
    m_order = smooth.spec.m === nothing ? 2 : smooth.spec.m
    spline_order = m_order + 2

    # Linear extrapolation outside the knot support range (mgcv behaviour),
    # instead of silent all-zero basis rows.
    X_new = _bspline_basis_extrap(x_new, knots, spline_order)

    if smooth.constraint !== nothing
        C = smooth.constraint
        Z = _constraint_basis(C, size(X_new, 2))
        return X_new * Z
    end
    return X_new
end

# ============================================================================
# Cyclic P-splines: periodic B-spline basis with cyclic difference penalty
# ============================================================================

"""
    _cyclic_diff_penalty(k, d) -> Matrix{Float64}

Construct the d-th order cyclic difference penalty matrix D'D of size k × k.
D is the k × k cyclic finite difference matrix where rows wrap around.
"""
function _cyclic_diff_penalty(k::Int, d::Int)
    d >= 0 || throw(ArgumentError("penalty order d must be ≥ 0"))
    d < k || throw(ArgumentError("penalty order d=$d must be < k=$k"))

    D = zeros(k, k)
    @inbounds for i in 1:k
        for j in 0:d
            col = mod1(i + j, k)
            D[i, col] += (-1)^(d - j) * binomial(d, j)
        end
    end
    return D' * D
end

function _smooth_construct(
        ::CyclicPSpline, spec::SmoothSpec, data, user_knots;
        absorb_cons::Bool = true
    )
    length(spec.term_vars) == 1 ||
        throw(ArgumentError("Cyclic P-splines only support 1d smooths"))
    var = spec.term_vars[1]
    x = Float64.(Tables.getcolumn(data, var))
    n = length(x)

    k = min(spec.k, n)
    m_order = spec.m === nothing ? 2 : spec.m  # difference penalty order
    spline_order = m_order + 2  # B-spline order (degree + 1)
    degree = spline_order - 1

    ndx = k  # number of intervals = number of basis functions after wrapping
    ndx >= 2 || throw(
        ArgumentError(
            "k=$k too small for cyclic P-spline (need k ≥ 2)"
        )
    )

    lo, hi = minimum(x), maximum(x)
    period = hi - lo
    period > 0 || throw(ArgumentError("Data range is zero — cannot build cyclic basis"))

    if user_knots !== nothing
        interior = Float64.(user_knots)
        dk = length(interior) > 1 ? interior[2] - interior[1] : period
    else
        # Place ndx+1 evenly spaced knots spanning [lo, hi]
        interior = collect(range(lo, hi; length = ndx + 1))
        dk = interior[2] - interior[1]
    end

    # Extend by degree knots on each side for B-spline evaluation
    knot_vec = vcat(
        [interior[1] - dk * i for i in degree:-1:1],
        interior,
        [interior[end] + dk * i for i in 1:degree],
    )

    # B-spline basis (n × (ndx + degree))
    X_full = _bspline_basis(x, knot_vec, spline_order)

    # Wrap: add the last `degree` columns onto the first `degree` columns
    X = X_full[:, 1:ndx]
    @inbounds for j in 1:degree
        X[:, j] .+= X_full[:, ndx + j]
    end

    # Cyclic difference penalty
    S = _cyclic_diff_penalty(ndx, m_order)
    penalties = Matrix{Float64}[S]

    # For cyclic d-th order differences, only constants are in the null space
    null_dim = 1
    pen_rank = ndx - null_dim

    # Raw basis for `bs=:sz` marginals; see the note in the PSpline path.
    if !absorb_cons
        return ConstructedSmooth(
            spec, X, penalties, knot_vec, null_dim, pen_rank,
            nothing, nothing, 0, 0,
            nothing, nothing, nothing,
            Int[],
        )
    end

    # Absorb constraints
    X_cons, S_cons, C, _ = absorb_constraints!(X, penalties)

    return ConstructedSmooth(
        spec, X_cons, S_cons,
        knot_vec,
        null_dim, pen_rank,
        C, nothing, 0, 0,
        nothing, nothing, nothing,
        Int[],
    )
end

function _predict_matrix(::CyclicPSpline, smooth::ConstructedSmooth, newdata)
    var = smooth.spec.term_vars[1]
    x_new = Float64.(Tables.getcolumn(newdata, var))
    knots = smooth.knots
    m_order = smooth.spec.m === nothing ? 2 : smooth.spec.m
    spline_order = m_order + 2
    degree = spline_order - 1

    # Recover period from knot vector
    lo = knots[degree + 1]
    hi = knots[end - degree]
    period = hi - lo

    # Map to [lo, hi) via modular arithmetic
    x_mod = lo .+ mod.(x_new .- lo, period)

    # Build B-spline basis at mapped points
    X_full = _bspline_basis(x_mod, knots, spline_order)
    ndx = size(X_full, 2) - degree

    # Wrap columns
    X = X_full[:, 1:ndx]
    @inbounds for j in 1:degree
        X[:, j] .+= X_full[:, ndx + j]
    end

    if smooth.constraint !== nothing
        C = smooth.constraint
        Z = _constraint_basis(C, size(X, 2))
        return X * Z
    end
    return X
end
