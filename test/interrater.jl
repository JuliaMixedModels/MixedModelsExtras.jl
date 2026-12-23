# Shrout & Fleiss (1979), Table 2: six targets rated by four judges.
# The published values are ICC(1,1) = 0.17, ICC(2,1) = 0.29, ICC(3,1) = 0.71.
const SF_RATINGS = [9 2 5 8
                    6 1 3 2
                    8 4 6 8
                    7 1 2 6
                    10 5 6 9
                    6 2 4 7]

const SF_LONG = DataFrame(; target=repeat(1:6; outer=4),
                          rater=repeat(1:4; inner=6),
                          score=float(vec(SF_RATINGS)))

@testset "Shrout & Fleiss (1979) Table 2" begin
    result = icc(SF_LONG; target=:target, rater=:rater, score=:score)
    @test result isa InterraterICCTable
    @test length(result) == 6

    # point estimates, as published
    @test result.ICC1.estimate ≈ 0.1657 atol = 5e-5
    @test result.ICCA1.estimate ≈ 0.2898 atol = 5e-5
    @test result.ICCC1.estimate ≈ 0.7148 atol = 5e-5
    @test result.ICC1k.estimate ≈ 0.4428 atol = 5e-5
    @test result.ICCAk.estimate ≈ 0.6201 atol = 5e-5
    @test result.ICCCk.estimate ≈ 0.9093 atol = 5e-5

    # confidence intervals, cross-checked against R's psych::ICC (printed to 4 decimals)
    @test all(isapprox.(confint(result.ICC1), (-0.1329, 0.7226); atol=5e-5))
    @test all(isapprox.(confint(result.ICCA1), (0.0188, 0.7611); atol=5e-5))
    @test all(isapprox.(confint(result.ICCC1), (0.3425, 0.9459); atol=5e-5))
    @test all(isapprox.(confint(result.ICCAk), (0.0711, 0.9272); atol=5e-5))

    @testset "naming" begin
        @test result.ICCA1.name == "ICC(A,1)"
        @test result.ICCA1.alias == "ICC(2,1)"
        # Shrout & Fleiss spellings index the same coefficients
        @test result[:ICC11] === result.ICC1
        @test result[:ICC21] === result.ICCA1
        @test result[:ICC31] === result.ICCC1
        @test result[:ICC2k] === result.ICCAk
        @test_throws KeyError result[:ICC99]
    end

    @testset "single coefficients" begin
        single = icc(SF_LONG; target=:target, rater=:rater, score=:score,
                     model=:twoway, type=:agreement, unit=:single)
        @test single isa InterraterICC
        @test single.estimate ≈ result.ICCA1.estimate
        @test icc(SF_LONG; target=:target, rater=:rater, score=:score,
                  type=:consistency).estimate ≈ result.ICCC1.estimate
        @test icc(SF_LONG; target=:target, rater=:rater, score=:score,
                  model=:oneway).estimate ≈ result.ICC1.estimate
        @test icc(SF_LONG; target=:target, rater=:rater, score=:score,
                  unit=:average).estimate ≈ result.ICCAk.estimate
    end

    @testset "variance components and bias test" begin
        c = result.ICCA1
        ms = c.meansquares
        # Liljequist et al. (2019) eq. 11
        @test c.varcomp.subject ≈ (ms.subject - ms.residual) / c.k
        @test c.varcomp.rater ≈ (ms.rater - ms.residual) / c.n
        @test c.varcomp.residual ≈ ms.residual
        # the within-subject mean square decomposes into rater and residual parts
        @test ms.within ≈
              ((c.k - 1) * ms.rater + (c.n - 1) * (c.k - 1) * ms.residual) /
              (c.n * (c.k - 1))

        # these judges differ systematically, which is exactly why ICC(C,1) is so
        # much larger than ICC(A,1) here
        @test c.biastest.F ≈ ms.rater / ms.residual
        @test c.biastest.p < 0.001
        @test result.ICCC1.estimate > result.ICCA1.estimate
    end

    @testset "level" begin
        wide = icc(SF_LONG; target=:target, rater=:rater, score=:score,
                   type=:consistency, level=0.99)
        narrow = icc(SF_LONG; target=:target, rater=:rater, score=:score,
                     type=:consistency, level=0.90)
        @test first(confint(wide)) < first(confint(narrow))
        @test last(confint(wide)) > last(confint(narrow))
        @test_throws ArgumentError confint(narrow; level=0.95)
        @test confint(narrow; level=0.90) == confint(narrow)
    end
end

@testset "estimators" begin
    anova = icc(SF_LONG; target=:target, rater=:rater, score=:score)
    reml = icc(SF_LONG; target=:target, rater=:rater, score=:score, estimator=:lmm)
    ml = icc(SF_LONG; target=:target, rater=:rater, score=:score, estimator=:lmm,
             reml=false)

    # on balanced data with an interior optimum, REML reproduces the ANOVA estimators
    # up to the tolerance of the optimizer
    for (a, r) in zip(anova, reml)
        @test a.estimate ≈ r.estimate rtol = 1e-5
    end
    # ML differs, because it does not correct for the estimation of the mean
    @test ml.ICCC1.estimate != reml.ICCC1.estimate

    # exact F intervals are only defined for the ANOVA estimator
    @test isnan(reml.ICCA1.lower)
    @test_throws ArgumentError confint(reml.ICCA1)
    @test reml.ICCA1.estimator === :lmm
end

@testset "unbalanced and incomplete data" begin
    incomplete = SF_LONG[1:(end - 1), :]
    @test_throws ArgumentError icc(incomplete; target=:target, rater=:rater, score=:score)
    # the mixed-model estimator handles it
    result = icc(incomplete; target=:target, rater=:rater, score=:score, estimator=:lmm)
    @test result isa InterraterICCTable
    # reference values computed from the REML variance components of lme4 fits,
    # lmer(y ~ 1 + (1 | target) + (1 | rater)) and, for the one-way coefficients,
    # lmer(y ~ 1 + (1 | target)). Average measures refer to the harmonic mean number of
    # ratings per target, not to the number of raters.
    @test result.ICCA1.k == 4
    @test result.ICCA1.ratings_per_target ≈ 3.789473684
    @test result.ICC1.estimate ≈ 0.1959678 atol = 1e-3
    @test result.ICCA1.estimate ≈ 0.3054301 atol = 1e-3
    @test result.ICCC1.estimate ≈ 0.7268803 atol = 1e-3
    @test result.ICC1k.estimate ≈ 0.4801450 atol = 1e-3
    @test result.ICCAk.estimate ≈ 0.6249600 atol = 1e-3
    @test result.ICCCk.estimate ≈ 0.9097904 atol = 1e-3
    @test result.ICCA1.varcomp.rater ≈ 5.0646293 rtol = 1e-2

    # the F tests are not defined for incomplete data
    @test all(c -> isnan(c.F) && isnan(c.p) && isnan(c.biastest.p), result)
    str = sprint(show, MIME("text/plain"), result)
    @test occursin("3.7895 ratings per target", str)
    @test !occursin("rater bias", str)
    str = sprint(show, MIME("text/plain"), result.ICCA1)
    @test !occursin("p = ", str)

    # missing scores are the same as absent rows
    withmissing = allowmissing(SF_LONG)
    withmissing.score[end] = missing
    viamissing = icc(withmissing; target=:target, rater=:rater, score=:score,
                     estimator=:lmm)
    @test viamissing.ICCAk.estimate ≈ result.ICCAk.estimate

    duplicated = vcat(SF_LONG, SF_LONG[1:1, :])
    @test_throws ArgumentError icc(duplicated; target=:target, rater=:rater, score=:score)
end

@testset "different raters for each target" begin
    # the one-way design: rater labels are never shared between targets
    kwargs = (; target=:target, rater=:rater, score=:score, model=:oneway)
    nested = transform(SF_LONG, [:target, :rater] => ByRow((t, r) -> 10t + r) => :rater)
    for unit in (:single, :average)
        crossed = icc(SF_LONG; kwargs..., unit)
        result = icc(nested; kwargs..., unit)
        # the one-way coefficients do not depend on how the raters are labelled
        @test result.estimate ≈ crossed.estimate
        @test collect(confint(result)) ≈ collect(confint(crossed))
        @test result.F ≈ crossed.F
        @test result.df2 == 18
        @test result.k == 24
        @test result.ratings_per_target == 4
        # rater bias cannot be separated from noise
        @test isnan(result.biastest.F)
        @test !occursin("rater bias", sprint(show, MIME("text/plain"), result))

        lmm = icc(nested; kwargs..., unit, estimator=:lmm)
        @test lmm.estimate ≈ crossed.estimate rtol = 1e-4
        @test lmm.df2 == 18
    end

    # the two-way coefficients need raters to be shared
    @test_throws ArgumentError icc(nested; target=:target, rater=:rater, score=:score)
    # one-way ANOVA needs equally many ratings per target, and more than one
    @test_throws ArgumentError icc(nested[1:(end - 1), :]; kwargs...)
    @test_throws ArgumentError icc(nested[1:6, :]; kwargs...)
    @test_throws ArgumentError icc(nested[1:6, :]; kwargs..., estimator=:lmm)
    # the mixed model does not
    @test icc(nested[1:(end - 1), :]; kwargs..., estimator=:lmm).estimate ≈ 0.1959678 atol = 1e-3
end

@testset "negative estimates" begin
    # when the between-target mean square falls below the within-target mean square,
    # ICC(1) goes negative. Liljequist et al. (2019) note this is an unlucky sample,
    # not a meaningful value, so it is reported as-is rather than truncated at zero.
    noisy = DataFrame(; target=repeat(1:4; outer=3),
                      rater=repeat(1:3; inner=4),
                      score=float([1, 5, 1, 5, 5, 1, 5, 1, 1, 5, 1, 5]))
    result = icc(noisy; target=:target, rater=:rater, score=:score)
    @test result.ICC1.estimate < 0
    @test result.ICC1.estimate ≈
          (result.ICC1.meansquares.subject -
           result.ICC1.meansquares.within) /
          (result.ICC1.meansquares.subject +
           2 * result.ICC1.meansquares.within)

    # the mixed-model estimator constrains variances to be non-negative, so it returns a
    # boundary fit at zero instead, even in the presence of rater variance
    biased = transform(noisy, [:rater, :score] => ByRow((r, y) -> 4r + y) => :score)
    @test icc(biased; target=:target, rater=:rater, score=:score).ICC1.estimate < 0
    lmm = icc(biased; target=:target, rater=:rater, score=:score, estimator=:lmm)
    @test all(c -> c.estimate >= 0, lmm)
end

@testset "recovers known variance components" begin
    # simulate the Liljequist et al. (2019) measurement model
    #   x_ij = μ + r_i + c_j + v_ij
    # with known σ²r, σ²c and σ²v, then check that the estimates land close and that
    # the bias is detected
    rng = StableRNG(20250829)
    n, k = 200, 5
    σr, σc, σv = 3.0, 1.5, 1.0
    r = σr .* randn(rng, n)
    c = σc .* randn(rng, k)
    long = DataFrame(; target=repeat(1:n; outer=k),
                     rater=repeat(1:k; inner=n),
                     score=[10 + r[i] + c[j] + σv * randn(rng)
                            for j in 1:k for i in 1:n])
    result = icc(long; target=:target, rater=:rater, score=:score)

    vc = result.ICCA1.varcomp
    @test vc.subject ≈ σr^2 rtol = 0.2
    @test vc.residual ≈ σv^2 rtol = 0.2

    # the population values these estimate (Liljequist et al., eqs. for ρ₂A and ρ₂C)
    ρ_agreement = σr^2 / (σr^2 + σc^2 + σv^2)
    ρ_consistency = σr^2 / (σr^2 + σv^2)
    @test result.ICCA1.estimate ≈ ρ_agreement rtol = 0.25
    @test result.ICCC1.estimate ≈ ρ_consistency rtol = 0.1

    # with real rater bias present, consistency exceeds agreement and ICC(1) --
    # which cannot separate bias from noise -- estimates neither
    @test result.ICCC1.estimate > result.ICCA1.estimate
end

@testset "errors and show" begin
    @test_throws ArgumentError icc(SF_LONG; target=:nope, rater=:rater, score=:score)
    @test_throws ArgumentError icc(SF_LONG; target=:target, rater=:rater, score=:score,
                                   estimator=:bogus)
    @test_throws ArgumentError icc(SF_LONG; target=:target, rater=:rater, score=:score,
                                   model=:bogus)
    @test_throws ArgumentError icc(SF_LONG; target=:target, rater=:rater, score=:score,
                                   type=:bogus)
    @test_throws ArgumentError icc(SF_LONG; target=:target, rater=:rater, score=:score,
                                   unit=:bogus)
    @test_throws ArgumentError icc(SF_LONG; target=:target, rater=:rater, score=:score,
                                   level=1.5)
    @test_throws ArgumentError icc(42; target=:target, rater=:rater, score=:score)

    # at least two targets and two raters are needed
    tiny = DataFrame(; target=[1, 1], rater=[1, 2], score=[1.0, 2.0])
    @test_throws ArgumentError icc(tiny; target=:target, rater=:rater, score=:score)

    @testset "show" begin
        result = icc(SF_LONG; target=:target, rater=:rater, score=:score)
        table_str = sprint(show, MIME("text/plain"), result)
        @test occursin("ICC(A,1)", table_str)
        @test occursin("ICC(2,1)", table_str)
        @test occursin("rater bias", table_str)

        single_str = sprint(show, MIME("text/plain"), result.ICCA1)
        @test occursin("ICC(A,1) [ICC(2,1)]", single_str)
        @test occursin("variance components", single_str)
        @test occursin("95% CI", single_str)

        # the lmm estimator has no exact interval, so none is printed
        lmm_str = sprint(show, MIME("text/plain"),
                         icc(SF_LONG; target=:target, rater=:rater, score=:score,
                             estimator=:lmm, type=:consistency))
        @test !occursin("95% CI", lmm_str)
    end
end
