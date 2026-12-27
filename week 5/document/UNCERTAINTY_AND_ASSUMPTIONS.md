# Week 5: uncertainty and independence

## Model and information

Use `F=(1-p)H+pG`, where H is no-attack and G is attack. The SuMPE paper's
reference-component weight is `kappa=1-p`. Therefore the rate estimate is
`1-c_hat*kappa_retained`, not `c_hat*(1-kappa_retained)`.

Each evaluation history has a fixed generating probability p. Attack indicators
are i.i.d. Bernoulli(p). Conditional trust values are independently generated
and clipped to [0,1]. The number of attacks is random; it is not fixed to np.
The Gaussian parameter SD is 0.14 in every case. Clipping creates atoms at
the endpoints and changes actual means/SDs, reported separately.

For each history, a fresh reference H sample (4,000), labeled H calibration
(4,000), and labeled G calibration (4,000) use distinct SeedSequence streams
independent of the evaluation mixture and estimator randomness. Independent
histories regenerate all calibration, so their variation includes calibration
error. Checkpoints within a history are dependent prefixes, not new trials.

Original MPE sees F and reference H. Estimated SuMPE and histogram/CDF
comparators also see labeled H/G calibration. They assume the same conditional
H/G laws apply to calibration and evaluation. Simulator means, target p,
evaluation attack labels, and identities are not provided to learned methods.
Only the explicitly named oracle uses p and simulator parameters.

## What the paper actually states

The local `Mixture Proportion Estimation Beyond Irreducibility.pdf`, Algorithm 1
and Appendix A.5, specifies i.i.d. samples from F and H. Theorem 3.2 requires
a valid, sufficiently tight posterior upper bound; Corollary 3.3 still requires
a valid (possibly loose) upper bound. Merely keeping acceptance in [0,1] does
not satisfy these requirements.

Theorem 4.1 is a conditional asymptotic high-probability rate with an unspecified
constant C and a minimum-attainment assumption. It is not an operational
finite-sample 95% CI for the vendored TIcE wrapper. The retention-c bound is not
a CI for p. TIcE's internal delta=0.2 must not be relabeled as a 95% rate CI.

The current estimated acceptance learns the target prior from the same F prefix.
Its posterior is not certified as an upper bound, and conditioning on that fit
does not automatically produce the paper's fixed-acceptance retained i.i.d.
sample. These are empirical methods in this benchmark, not an automatic theorem
application. The oracle is not evidence of learning an unknown rate.

The older allocation game has additional problems for i.i.d. claims: burst
probabilities vary by round, and mimicry/poisoning depend on accumulated state.
Conditionally independent Gaussian noise does not make those adaptive trust
histories stationary i.i.d. mixtures. Week 5 deliberately excludes this issue.

## Added confidence set for the true p of one history

This construction is separate from SuMPE and uses independently labeled H/G
calibration. It is valid under stationary i.i.d. sampling and matching
class-conditional calibration laws. It does not assume continuous distributions.

Let the empirical CDFs be Fhat, Hhat, Ghat, based on n, mH, mG observations.
At a fixed n set delta=0.05 and allocate delta/3 to each sample. DKW gives

`P(sup_x |Shat(x)-S(x)| > epsilon_S) <= delta/3`,

where `epsilon_S = sqrt(log(6/delta)/(2*nS))`.

A union bound gives probability at least 1-delta for all three CDF events.
Independence between the three samples is present in the simulator, although
the union bound itself does not require independence between events. Each
sample must still satisfy its own i.i.d. DKW assumptions.

Since F=(1-p)H+pG, on those events the true p satisfies, at every x,

`|Fhat-Hhat-p*(Ghat-Hhat)| <= epsilon_F+(1-p)*epsilon_H+p*epsilon_G`.

Intersect these inequalities over the 65 fixed x thresholds and q in [0,1],
substituting q for p to obtain the confidence set C_n. Restricting to a finite
grid cannot reduce coverage; it can only make the set wider. Each constraint is
linear in q after separating its two signs. Their intersection is an interval,
possibly empty. The code reports an empty set, never fabricates endpoints.

Therefore `P(p belongs to C_n) >= 0.95` for every fixed checkpoint under the
stated model, unconditional over fresh calibration. This is NOT simultaneous
coverage over all checkpoints and NOT an anytime-valid confidence sequence.
It is not a method-specific interval for SuMPE or MLE and need not be centered
on their point estimates. All methods are shown the same external rate set.

The interval includes finite-calibration uncertainty. Evaluation n growing with
calibration fixed need not shrink the interval to zero. Close H/G CDFs yield
wide intervals or no supported point estimate, expressing weak identification.

## Other quantities

- Between-history SD describes dispersion of estimator outputs.
- Student-t mean +/- t*SD/sqrt(R) is an approximate CI for the mean OUTPUT
  over R successful independent histories. It does not target an individual p
  or correct estimator bias. Boundary/skewed distributions and small R can make
  the approximation poor. Zero observed SD is not zero rate uncertainty.
- Error summaries are conditional on estimator success. Failure counts and
  attempted counts remain explicit. No fallback or carried-forward value is used.
- Coverage validation uses a disjoint seed namespace and 500 independent
  calibration/evaluation histories per scenario/p cell. Coverage is evaluated
  separately at n=100, 500, 2000. The same validation history's prefixes are
  dependent, so they are never pooled as independent trials. Exact binomial
  intervals quantify Monte Carlo uncertainty in the coverage fraction, not p.

## Primary references

- Zhu et al. (2023), https://proceedings.mlr.press/v202/zhu23c.html
- Massart (1990), https://doi.org/10.1214/aop/1176990746

The confidence-set inversion is an added derivation, not a method claimed to
appear in Zhu et al. The theorem provides the coverage argument; simulations
check the implementation rather than proving the theorem from data.
