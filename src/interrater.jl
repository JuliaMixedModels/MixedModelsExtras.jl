####
#### Inter-rater reliability ICCs (Shrout & Fleiss 1979; McGraw & Wong 1996)
####
#### These are computed from a "targets × raters" design rather than from a
#### fitted mixed model, although a linear mixed model can be used as the
#### estimator of the underlying variance components.
####

"""
    InterraterICC{T<:AbstractFloat}

A single inter-rater reliability intraclass correlation coefficient, as computed
by [`icc`](@ref) from a table of ratings.

In addition to the point estimate and its confidence interval, this object carries
the quantities that Liljequist, Elfving and Skavberg Roaldsen (2019) recommend
reporting alongside an ICC: the estimated variance components and a test for the
presence of systematic bias between raters.

# Fields
- `name`: the McGraw & Wong (1996) name, e.g. `"ICC(A,1)"`.
- `alias`: the corresponding Shrout & Fleiss (1979) name, e.g. `"ICC(2,1)"`.
- `estimate`: the point estimate.
- `lower`, `upper`, `level`: the confidence interval and its level. `NaN` when the
  estimator does not provide an interval (see `confint`).
- `F`, `df1`, `df2`, `p`: the F test of the null hypothesis that the ICC is zero. `NaN`
  when the design is not balanced, because the test is then not defined.
- `varcomp`: a `NamedTuple` `(; subject, rater, residual)` of the estimated variance
  components ``σ̂²_r``, ``σ̂²_c`` and ``σ̂²_v``.
- `meansquares`: a `NamedTuple` `(; subject, rater, residual, within)` of the mean
  squares (`MSR`, `MSC`, `MSE`, `MSW`; in the notation of Liljequist et al., `MSBS`,
  `MSBM`, `MSE` and `MSWS`).
- `biastest`: a `NamedTuple` `(; F, df1, df2, p)` for the F test `MSC / MSE` of the
  null hypothesis that there is no systematic difference between raters. `NaN` unless
  every rater rated every target exactly once.
- `n`, `k`: the number of targets and of raters.
- `ratings_per_target`: the (harmonic) mean number of ratings per target. This equals `k`
  when every rater rated every target, and is what the average-measures coefficients
  refer to.
- `estimator`: `:anova` or `:lmm`.

See also [`icc`](@ref), [`InterraterICCTable`](@ref).
"""
struct InterraterICC{T<:AbstractFloat}
    name::String
    alias::String
    estimate::T
    lower::T
    upper::T
    level::Float64
    F::T
    df1::T
    df2::T
    p::T
    varcomp::NamedTuple{(:subject, :rater, :residual),NTuple{3,T}}
    meansquares::NamedTuple{(:subject, :rater, :residual, :within),NTuple{4,T}}
    biastest::NamedTuple{(:F, :df1, :df2, :p),NTuple{4,T}}
    n::Int
    k::Int
    ratings_per_target::Float64
    estimator::Symbol
end

"""
    InterraterICCTable{T}

The full set of six inter-rater ICCs computed from the same table of ratings, as
returned by [`icc`](@ref) when no `model`, `type` or `unit` is specified.

Liljequist, Elfving and Skavberg Roaldsen (2019) recommend computing and comparing the
three single-measure coefficients: rather than committing to one ANOVA model in advance,
let the data show whether systematic rater bias is present. The average-measure
coefficients are included for completeness.

Iterating over this object yields the individual [`InterraterICC`](@ref) values, and they
can also be accessed by name:

```julia
result = icc(ratings; target=:subj, rater=:judge, score=:y)
result.ICCA1     # absolute agreement, single rater
result[:ICC11]   # Shrout & Fleiss aliases work too
```
"""
struct InterraterICCTable{T<:AbstractFloat}
    coefficients::Vector{InterraterICC{T}}
end

Base.length(t::InterraterICCTable) = length(t.coefficients)
Base.iterate(t::InterraterICCTable, s...) = iterate(t.coefficients, s...)
Base.eltype(::Type{InterraterICCTable{T}}) where {T} = InterraterICC{T}

# canonical key => (McGraw-Wong name, Shrout-Fleiss name)
const _ICC_NAMES = (ICC1=("ICC(1)", "ICC(1,1)"),
                    ICCA1=("ICC(A,1)", "ICC(2,1)"),
                    ICCC1=("ICC(C,1)", "ICC(3,1)"),
                    ICC1k=("ICC(k)", "ICC(1,k)"),
                    ICCAk=("ICC(A,k)", "ICC(2,k)"),
                    ICCCk=("ICC(C,k)", "ICC(3,k)"))

# Shrout & Fleiss spellings accepted as lookup keys
const _ICC_ALIASES = (ICC11=:ICC1, ICC21=:ICCA1, ICC31=:ICCC1,
                      ICC2k=:ICCAk, ICC3k=:ICCCk)

function Base.getindex(t::InterraterICCTable, key::Symbol)
    canonical = get(_ICC_ALIASES, key, key)
    idx = findfirst(==(canonical), keys(_ICC_NAMES))
    isnothing(idx) &&
        throw(KeyError(key))
    return t.coefficients[idx]
end

Base.getindex(t::InterraterICCTable, i::Integer) = t.coefficients[i]
function Base.propertynames(::InterraterICCTable)
    return (keys(_ICC_NAMES)..., keys(_ICC_ALIASES)...,
            :coefficients)
end

function Base.getproperty(t::InterraterICCTable, key::Symbol)
    key === :coefficients && return getfield(t, :coefficients)
    return t[key]
end

####
#### mean squares
####

"""
    _rating_design(tbl, target, rater, score)

Extract the non-missing ratings from a long-format table and describe their design.

`per_target` and `per_rater` are the harmonic mean numbers of ratings per target and per
rater. `complete` indicates that every rater rated every target exactly once and `balanced`
that every target has the same number of ratings, whoever they are from.
"""
function _rating_design(tbl, target::Symbol, rater::Symbol, score::Symbol)
    cols = Tables.columns(tbl)
    for col in (target, rater, score)
        Tables.columnindex(cols, col) == 0 &&
            throw(ArgumentError("Column $(repr(col)) not found in the table. " *
                                "Available columns: $(collect(Tables.columnnames(cols)))."))
    end
    yvals = Tables.getcolumn(cols, score)
    keep = findall(!ismissing, yvals)
    targets = Tables.getcolumn(cols, target)[keep]
    raters = Tables.getcolumn(cols, rater)[keep]
    scores = Float64[yvals[i] for i in keep]

    n = length(unique(targets))
    k = length(unique(raters))
    n > 1 || throw(ArgumentError("At least two targets are required, got $n."))
    k > 1 || throw(ArgumentError("At least two raters are required, got $k."))

    target_counts = values(countmap(targets))
    unique_pairs = allunique(zip(targets, raters))
    return (; targets, raters, scores, n, k,
            per_target=harmmean(target_counts),
            per_rater=harmmean(values(countmap(raters))),
            unique_pairs,
            complete=unique_pairs && length(scores) == n * k,
            balanced=allequal(target_counts))
end

"""
    _meansquares_anova(design, model)

ANOVA mean squares for a design from [`_rating_design`](@ref). A two-way analysis needs
every rater to have rated every target. A one-way analysis only needs the same number of
ratings for each target, because it does not use the identity of the raters.
"""
function _meansquares_anova(design, model)
    (; targets, raters, scores, n, k) = design
    design.unique_pairs ||
        throw(ArgumentError("Duplicate ratings found. Each target-rater combination must " *
                            "occur at most once."))
    tindex = Dict(lev => i for (i, lev) in enumerate(unique(targets)))
    if design.complete
        rindex = Dict(lev => j for (j, lev) in enumerate(unique(raters)))
        Y = Matrix{Float64}(undef, n, k)
        for (t, r, y) in zip(targets, raters, scores)
            Y[tindex[t], rindex[r]] = y
        end
        return _meansquares(Y)
    end
    if model !== :oneway
        throw(ArgumentError("The ANOVA estimator requires a complete, balanced " *
                            "targets × raters design, but $(n * k - length(scores)) of " *
                            "the $(n * k) target-rater combinations are missing. Use " *
                            "`estimator=:lmm` to handle incomplete data, or " *
                            "`model=:oneway` if each target was rated by different " *
                            "raters."))
    end
    design.balanced ||
        throw(ArgumentError("The one-way ANOVA estimator requires the same number of " *
                            "ratings for every target. Use `estimator=:lmm` to handle " *
                            "unbalanced data."))
    m = length(scores) ÷ n
    m > 1 || throw(ArgumentError("At least two ratings per target are required."))
    Y = Matrix{Float64}(undef, m, n)
    filled = zeros(Int, n)
    for (t, y) in zip(targets, scores)
        i = tindex[t]
        Y[filled[i] += 1, i] = y
    end
    means = vec(mean(Y; dims=1))
    return (; subject=m * var(means), rater=NaN, residual=NaN,
            within=mean(vec(var(Y; dims=1))))
end

"""
    _meansquares(Y::AbstractMatrix)

Two-way ANOVA mean squares for an `n × k` matrix of ratings. Returns
`(; subject, rater, residual, within)`, i.e. `MSR`, `MSC`, `MSE` and `MSW` in the
notation of McGraw & Wong (1996) (`BMS`, `JMS`, `EMS` and `WMS` in that of Shrout & Fleiss
1979; `MSBS`, `MSBM`, `MSE` and `MSWS` in that of Liljequist et al. 2019).
"""
function _meansquares(Y::AbstractMatrix{T}) where {T}
    n, k = size(Y)
    grand = mean(Y)
    rowmeans = vec(mean(Y; dims=2))
    colmeans = vec(mean(Y; dims=1))

    ssr = k * sum(abs2, rowmeans .- grand)
    ssc = n * sum(abs2, colmeans .- grand)
    sse = zero(T)
    ssw = zero(T)
    for j in axes(Y, 2), i in axes(Y, 1)
        sse += abs2(Y[i, j] - rowmeans[i] - colmeans[j] + grand)
        ssw += abs2(Y[i, j] - rowmeans[i])
    end

    return (; subject=ssr / (n - 1),
            rater=ssc / (k - 1),
            residual=sse / ((n - 1) * (k - 1)),
            within=ssw / (n * (k - 1)))
end

"""
    _meansquares_lmm(design, model; reml=true)

Estimate the mean squares implied by linear mixed models. Unlike
[`_meansquares_anova`](@ref), this works for unbalanced and incomplete designs, and for a
balanced design with an interior optimum it reproduces the ANOVA mean squares when
`reml=true`, up to the tolerance of the optimizer.

The two-way mean squares come from a model with crossed random intercepts for target and
rater, and the one-way mean squares from a model with a random intercept for target only.
The one-way coefficients cannot be derived from the two-way fit, because how the rater
variance is divided between and within targets depends on the design. `model` restricts the
fits to the ones needed for that model; if it is `nothing`, both are fit.
"""
function _meansquares_lmm(design, model; reml::Bool=true)
    maximum(values(countmap(design.targets))) > 1 ||
        throw(ArgumentError("At least two ratings per target are required."))
    tbl = (; score=design.scores, target=design.targets, rater=design.raters)
    kk, nn = design.per_target, design.per_rater

    # invert the expected mean squares to stay on the ANOVA scale, so that the
    # same ICC and variance-component formulas apply to both estimators
    subject = rater = residual = within = subject_oneway = NaN
    if model !== :oneway
        m = fit(MixedModel, @formula(score ~ 1 + (1 | target) + (1 | rater)), tbl;
                REML=reml, progress=false)
        σρ = VarCorr(m).σρ
        σ²r, σ²c, σ²v = abs2(only(σρ.target.σ)), abs2(only(σρ.rater.σ)), varest(m)
        subject, rater, residual = kk * σ²r + σ²v, nn * σ²c + σ²v, σ²v
        within = σ²c + σ²v
    end
    if model !== :twoway
        m = fit(MixedModel, @formula(score ~ 1 + (1 | target)), tbl;
                REML=reml, progress=false)
        within = varest(m)
        subject_oneway = kk * abs2(only(VarCorr(m).σρ.target.σ)) + within
    end
    return (; twoway=(; subject, rater, residual, within),
            oneway=(; subject=subject_oneway, rater, residual, within))
end

####
#### the coefficients themselves
####

function _interrater_icc(ms, design, model::Symbol, type::Symbol, unit::Symbol,
                         level::Real, estimator::Symbol)
    # for a complete design these are just the numbers of targets and of raters
    n, k = design.per_rater, design.per_target
    msr, msc, mse, msw = ms.subject, ms.rater, ms.residual, ms.within

    # variance components, following Liljequist et al. (2019, eqs. 11 and 26).
    # the one-way model cannot separate rater bias from noise, so σ²c is folded
    # into the residual there.
    varcomp = if model === :oneway
        (; subject=(msr - msw) / k, rater=zero(msr), residual=msw)
    else
        (; subject=(msr - mse) / k, rater=(msc - mse) / n, residual=mse)
    end

    single = unit === :single
    estimate, Fstat, df1, df2 = if model === :oneway
        est = single ? (msr - msw) / (msr + (k - 1) * msw) : (msr - msw) / msr
        (est, msr / msw, float(design.n - 1), float(design.n * (k - 1)))
    elseif type === :consistency
        est = single ? (msr - mse) / (msr + (k - 1) * mse) : (msr - mse) / msr
        (est, msr / mse, float(n - 1), float((n - 1) * (k - 1)))
    else # :agreement
        est = single ? (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n) :
              (msr - mse) / (msr + (msc - mse) / n)
        (est, msr / mse, float(n - 1), float((n - 1) * (k - 1)))
    end

    # the F tests are only defined for balanced data
    if model === :oneway ? design.balanced : design.complete
        p = ccdf(FDist(df1, df2), Fstat)
    else
        Fstat = df1 = df2 = p = NaN
    end

    lower, upper = if estimator === :anova
        _interrater_interval(ms, n, k, model, type, unit, estimate, Fstat, df1, df2, level)
    else
        (oftype(estimate, NaN), oftype(estimate, NaN))
    end

    # Liljequist et al.'s test for the presence of systematic rater bias
    biastest = if design.complete && !isnan(msc)
        fbias, dfb1, dfb2 = msc / mse, float(k - 1), float((n - 1) * (k - 1))
        (; F=fbias, df1=dfb1, df2=dfb2, p=ccdf(FDist(dfb1, dfb2), fbias))
    else
        (; F=NaN, df1=NaN, df2=NaN, p=NaN)
    end

    key = _icc_key(model, type, unit)
    name, alias = _ICC_NAMES[key]

    return InterraterICC(name, alias, estimate, lower, upper, Float64(level),
                         Fstat, df1, df2, p,
                         map(x -> oftype(estimate, x), varcomp),
                         map(x -> oftype(estimate, x), ms),
                         map(x -> oftype(estimate, x), biastest),
                         design.n, design.k, design.per_target, estimator)
end

function _icc_key(model::Symbol, type::Symbol, unit::Symbol)
    single = unit === :single
    model === :oneway && return single ? :ICC1 : :ICC1k
    type === :consistency && return single ? :ICCC1 : :ICCCk
    return single ? :ICCA1 : :ICCAk
end

"""
    _interrater_interval(...)

Confidence limits for the ANOVA estimators, following Shrout & Fleiss (1979)
and McGraw & Wong (1996). The one-way and consistency forms invert the usual F
statistic directly and are exact; the absolute-agreement form is an approximation based on
Satterthwaite degrees of freedom.
"""
function _interrater_interval(ms, n::Real, k::Real, model::Symbol, type::Symbol,
                              unit::Symbol, estimate, Fstat, df1, df2, level::Real)
    α = 1 - level
    msr, msc, mse = ms.subject, ms.rater, ms.residual
    single = unit === :single

    if model === :oneway || type === :consistency
        fl = Fstat / quantile(FDist(df1, df2), 1 - α / 2)
        fu = Fstat * quantile(FDist(df2, df1), 1 - α / 2)
        single && return ((fl - 1) / (fl + k - 1), (fu - 1) / (fu + k - 1))
        return (1 - 1 / fl, 1 - 1 / fu)
    end

    # absolute agreement: McGraw & Wong (1996), Table 7. The interval is always
    # derived for the single-measurement form and then stepped up with the
    # Spearman-Brown formula for the average-measurement form.
    r = single ? estimate : estimate / (k - (k - 1) * estimate)
    fj = msc / mse
    num = (n - 1) * (k - 1) * abs2(k * r * fj + n * (1 + (k - 1) * r) - k * r)
    den = (n - 1) * k^2 * abs2(r) * abs2(fj) + abs2(n * (1 + (k - 1) * r) - k * r)
    ν = num / den

    fu = quantile(FDist(df1, ν), 1 - α / 2)
    fl = quantile(FDist(ν, df1), 1 - α / 2)

    lower = n * (msr - fu * mse) /
            (fu * (k * msc + (k * n - k - n) * mse) + n * msr)
    upper = n * (fl * msr - mse) /
            (k * msc + (k * n - k - n) * mse + n * fl * msr)

    single && return (lower, upper)
    return (k * lower / (1 + (k - 1) * lower), k * upper / (1 + (k - 1) * upper))
end

####
#### show methods
####

function Base.show(io::IO, ::MIME"text/plain", x::InterraterICC)
    println(io, "$(x.name) [$(x.alias)]: ", _fmt(x.estimate))
    if !isnan(x.lower)
        println(io, "  $(round(Int, 100 * x.level))% CI: (", _fmt(x.lower), ", ",
                _fmt(x.upper), ")")
    end
    if !isnan(x.F)
        println(io, "  F($(_fmt(x.df1)), $(_fmt(x.df2))) = ", _fmt(x.F), ", p = ",
                _fmt(x.p))
    end
    println(io, "  ", _fmt_design(x), ", estimator = $(repr(x.estimator))")
    vc = x.varcomp
    print(io, "  variance components: subject = ", _fmt(vc.subject),
          ", rater = ", _fmt(vc.rater), ", residual = ", _fmt(vc.residual))
    b = x.biastest
    isnan(b.F) && return nothing
    println(io)
    print(io, "  rater bias: F($(_fmt(b.df1)), $(_fmt(b.df2))) = ", _fmt(b.F),
          ", p = ", _fmt(b.p))
    return nothing
end

Base.show(io::IO, x::InterraterICC) = show(io, MIME("text/plain"), x)

function Base.show(io::IO, ::MIME"text/plain", t::InterraterICCTable)
    first_coef = first(t.coefficients)
    println(io, "Intraclass correlation coefficients (", _fmt_design(first_coef), ")")
    pct = round(Int, 100 * first_coef.level)
    println(io, rpad("", 10), rpad("Shrout-Fleiss", 15), rpad("estimate", 12),
            "$(pct)% CI")
    for (i, c) in enumerate(t.coefficients)
        i == 1 || println(io)
        ci = isnan(c.lower) ? "" : "(" * _fmt(c.lower) * ", " * _fmt(c.upper) * ")"
        print(io, rpad(c.name, 10), rpad(c.alias, 15), rpad(_fmt(c.estimate), 12), ci)
    end
    b = first_coef.biastest
    isnan(b.F) && return nothing
    println(io)
    print(io, "rater bias: F($(_fmt(b.df1)), $(_fmt(b.df2))) = ", _fmt(b.F),
          ", p = ", _fmt(b.p))
    return nothing
end

Base.show(io::IO, t::InterraterICCTable) = show(io, MIME("text/plain"), t)

function _fmt_design(x::InterraterICC)
    str = "n = $(x.n) targets, k = $(x.k) raters"
    x.ratings_per_target ≈ x.k && return str
    return str * ", $(_fmt(x.ratings_per_target)) ratings per target"
end

_fmt(x::Integer) = string(x)
_fmt(x::AbstractFloat) = isnan(x) ? "NaN" : string(round(x; digits=4))

"""
    confint(x::InterraterICC; level=nothing)

The confidence interval for an inter-rater [`icc`](@ref), as a `(lower, upper)` tuple.

The interval is computed when the ICC itself is computed, because the F-based intervals
of Shrout & Fleiss (1979) and McGraw & Wong (1996) depend on the ANOVA mean squares.
Passing `level` therefore only checks that the requested level matches the one that
was used; to obtain a different level, recompute the ICC with `level` set there.

These intervals are available only for `estimator=:anova`. They are exact for the one-way
and consistency coefficients and approximate for absolute agreement. For `estimator=:lmm`,
use `MixedModels.parametricbootstrap` on the underlying model instead.
"""
function StatsBase.confint(x::InterraterICC; level=nothing)
    if isnan(x.lower)
        throw(ArgumentError("F-based confidence intervals are only available for " *
                            "`estimator=:anova`; this ICC was computed with " *
                            "`estimator=$(repr(x.estimator))`. Use " *
                            "`MixedModels.parametricbootstrap` for an interval instead."))
    end
    if !isnothing(level) && level != x.level
        throw(ArgumentError("This ICC was computed at level $(x.level); recompute it " *
                            "with `icc(...; level=$(level))` to obtain that interval."))
    end
    return (x.lower, x.upper)
end
