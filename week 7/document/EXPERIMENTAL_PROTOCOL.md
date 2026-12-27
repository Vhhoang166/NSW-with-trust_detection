# Week 7 experimental protocol

The main question is whether the frozen estimators recover a time-average
attack probability when the probability changes and observation noise is
correlated. A history represents one agent, outside the allocation game.

## Four cases

| Case | Probability | Observation noise |
|---|---|---|
| 1 | Constant at the schedule's final average, 0.5 | Independent N(0,1) |
| 2 | 0.8 -> 0.2 -> 0.5 | Independent N(0,1) |
| 3 | Constant 0.5 | Stationary AR(1), rho=0.8 |
| 4 | 0.8 -> 0.2 -> 0.5 | Stationary AR(1), rho=0.8 |

The phase lengths at 2,000 observations are exactly 667, 667 and 666. Labels
A_t are independent Bernoulli(p_t). They are generated independently of the
Gaussian noise process. Z_1 is standard normal, and
Z_t=0.8 Z_(t-1)+0.6 epsilon_t, with fresh iid standard-normal innovations.
Trust is clip(mu_(A_t)+0.14 Z_t,0,1), with unchanged Gaussian mean parameters
H/G=0.63/0.52, 0.70/0.30 and 0.80/0.30. The actual clipped distributions,
rather than untruncated Gaussian laws, are the H/G calibration targets.

## Target and information available to estimators

The target at prefix n is pbar_n=sum(p_t)/n. Record p_t and the realized
fraction sum(A_t)/n separately. Errors use pbar_n, never the current p_t or
the realized fraction. All estimates use full prefixes, not sliding windows.

The expected pooled CDF remains (1-pbar_n)H+pbar_n G, even with AR(1) noise:
stationarity preserves each one-round class-conditional trust law and labels
are independent of noise. This identity identifies the intended marginal
target; it does not supply concentration or convergence under dependence.

Each block has independent reference H, calibration H and calibration G
samples of 4,000 observations each. Estimated SuMPE, histogram MLE and
calibrated CDF use labeled H/G calibration. Original MPE uses only F and
reference H. No estimator receives evaluation labels, true probabilities,
Gaussian means, the schedule, or the AR coefficient. Under dependence,
histogram MLE is a marginal/composite-likelihood comparator, not a fitted
joint time-series likelihood. The learned SuMPE acceptance remains the
existing estimated adapter, not a certified posterior upper bound.

## Histories, pairing and checkpoints

There are 20 independent blocks per distribution pair: 60 independent blocks
and 240 paired case-histories. Within a block all cases share calibration,
label uniforms and Gaussian innovations. Cases 2 and 4 have identical labels;
Cases 3 and 4 have identical AR(1) noise. Cases 1 and 3 also share labels.
Pairing is deliberate; cases and overlapping prefixes are not independent
replications. All summaries use 20 attempted histories per cell.

Seed 20261102 and stream coordinates [seed, phase, scenario, history, role]
are retained. Roles 11/12/13 are reference/calibration, 14 label uniforms,
15 noise innovations. Inference uses role 1000 + case_index*n + checkpoint.
Main inference uses phase 0; held-out coverage uses phase 1. The new fourth
case adds index 3 without altering old streams. Twenty-five checkpoints
include n=50, every 100 observations, and both sides of phase boundaries.

## Uncertainty

For the two independent cases, invert a common external finite-grid bound.
At K=65 fixed thresholds and delta=0.05, evaluation radius is
sqrt(log(6K/delta)/(2n)) by Hoeffding plus a union bound. Reference class CDF
radii use independent calibration DKW bounds sqrt(log(6/delta)/(2m_H)) and
sqrt(log(6/delta)/(2m_G)). Invert the inequalities over q in [0,1]:

```
abs(Fhat - Hhat - q*(Ghat-Hhat)) <= eps_F + (1-q)*eps_H + q*eps_G.
```

This gives a common pointwise confidence set for pbar_n, not a native SuMPE
interval or an anytime-valid band. It allows independent non-identically
distributed evaluation data. Cases 3 and 4 have no primary interval. Their
old iid-DKW set is only a diagnostic, with its guarantee flag false.

Coverage checks use 200 fresh independent paired blocks per distribution
pair, separately at n=100,500,2000. Exact binomial intervals quantify Monte
Carlo uncertainty about coverage, not an individual rate. Mean-output
Student-t intervals across independent histories are separate and conditional
on success; they do not correct bias or establish individual-rate coverage.

## Interpretation

Figure 1 shows four cases and the correct prefix target. Table 1 and Figure 2
give mean, MAE, SD and success information; an accurate mean alone is
insufficient. Figure 3 checks dependence location: left is correlation of Z_t,
right of A_t, and lag means distance in rounds. It uses fixed-rate controls
to avoid mistaking a changing mean for stochastic dependence in raw sample ACF.

The other H/G pairs are supplementary. The Markov-label case is reused from
Week 6 and remains supplementary; it does not substitute for Case 4. No
adaptive attacks, random schedules, new dependent-data CI or allocation game
are added. State finite-experiment behavior, not proved convergence.
