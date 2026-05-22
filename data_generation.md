# Synthetic data generation — technical deep-dive

This document explains how `generate_saas_data.py` produces a realistic 24-month
B2B SaaS dataset, why each statistical choice was made, and how the five
intentional patterns are engineered into the data so they're statistically
detectable but not blatant.

## Design goals

1. **Realism over volume.** 4,000 accounts and 5.5M events is enough for every
   downstream analysis to be powered; more would just slow iteration.
2. **Reproducibility.** A fixed seed produces bit-identical output. Three RNG
   streams (numpy `default_rng`, Python `random`, `Faker.seed`) are all seeded
   from the same source.
3. **Engineered effects must be statistically detectable but not obvious.** A
   reviewer should have to *do the analysis* to find them; the data shouldn't
   shout "the answer is outbound_sales!" from a histogram.

## Statistical building blocks

| Phenomenon | Distribution | Why this one |
|---|---|---|
| Account lifetime | Weibull(shape > 1, tier-specific scale) | Shape > 1 → hazard rises with age (mature SaaS); scale by tier controls median life. |
| Event arrivals per user-day | Poisson(λ = tier_rate) | Standard counting process for independent-ish events. Tier rate captures heavier-usage tiers. |
| Inter-event jitter inside a window | Uniform within the active window | Simpler than a proper non-homogeneous Poisson and indistinguishable at the analytical grain we work at (daily roll-ups). |
| Account arrivals | Non-homogeneous Poisson with growing intensity | Mimics a healthy-but-not-explosive SaaS where monthly signups grow ~1.6× across the 24-month window. |
| Seat counts | Lognormal(log(tier_baseline), σ=0.35) | Right-skewed, never negative; matches real-world seat distributions. |

## The five engineered patterns

### Pattern 1 — Outbound sales retains ~25% better than paid search

In `CHANNEL_LIFETIME_MULT`:

```python
CHANNEL_LIFETIME_MULT = {
    "paid_search":    1.00,    # baseline
    "organic":        1.10,
    "outbound_sales": 1.25,    # +25% lifetime
    "referral":       1.18,
    "content":        1.08,
}
```

This multiplier scales the Weibull `scale` parameter for every account in that
channel. Because lifetimes are noisy (Weibull variance is non-trivial), at
N=4,000 the effect surfaces as a **~7% retention advantage** rather than the
naive 25% lifetime advantage — most of the engineered lift gets censored away
at the 24-month observation cutoff. That's actually realistic: real channel
effects in real data are also smaller than the "underlying" lifetime difference
because of censoring.

### Pattern 2 — Integration in first 14 days → 40% better retention

Two-step model:

```python
TIER_INTEGRATION_PROB = {
    "Starter": 0.25, "Growth": 0.50, "Business": 0.72, "Enterprise": 0.90,
}
P_EARLY_INTEGRATION = 0.55       # given ever-integrate, P(within 14 days)
INTEGRATION_BOOST   = 1.40       # lifetime multiplier when early
```

The probability of *ever* integrating depends on tier (Enterprise nearly
always does), but the conditional probability of doing it *early* is a flat
55% across tiers. That gives us a clean within-tier comparison: each tier has
some accounts that integrated early and some that didn't, with no tier-level
confound, so the within-tier lift in `analysis_4` controls for tier
composition by construction.

The 40% lifetime boost is **the strongest engineered effect** in the dataset.
It surfaces as a ~32% relative reduction in churn (60.3% → 49.6% for Starter)
because — again — the observation window censors much of the underlying boost.

### Pattern 3 — Enterprise: lower logo churn, higher seat churn

Two separate mechanisms produce this dual-direction effect:

```python
# Lower logo churn — much higher Weibull scale
TIER_WEIBULL = {
    "Starter":    {"shape": 1.10, "scale": 280},
    ...
    "Enterprise": {"shape": 1.35, "scale": 1100},   # 4× Starter's scale
}

# Higher seat churn — user-level deactivation probability
user_churn_p = 0.15 if a.tier != "Enterprise" else 0.30
```

In `build_users`, every user gets an independent chance to deactivate before
their account churns. For Enterprise this probability doubles. This produces
the realistic-feeling pattern where Enterprise companies stick around but the
seats inside them turn over more (people switch jobs, teams reorganize, etc.).
A naive churn analysis that only looks at logo churn misses half the story.

### Pattern 4 — Q4 cohorts retain slightly worse

```python
def quarter_penalty(signup_date):
    return 0.85 if signup_date.month in (10, 11, 12) else 1.00
```

A 15% reduction in Weibull scale for Q4 cohorts. The intuition: end-of-year
budget-cycle decisions are more rushed and less product-fit-driven than
mid-year purchases. At the observed scale this surfaces as ~3 pp worse
retention at age 6 months. Small but statistically detectable.

I originally had this at 0.92 (8% penalty) but it was lost in cohort-to-cohort
noise at N=4,000. Bumping to 0.85 keeps it subtle while making it reliably
detectable — a calibration that mirrors a real engineering decision: how big
does an effect need to be for your dataset size to detect it?

### Pattern 5 — Subtle quality degradation over time

```python
def cohort_quality_multiplier(signup_day_offset):
    frac = signup_day_offset / TOTAL_DAYS    # 0 at start, 1 at end
    return 1.0 - 0.10 * frac                  # ~10% drift across 24 months
```

Lifetime scale shrinks linearly over the 24-month window. By the final month
of the simulation, new cohorts have ~90% of the underlying lifetime that
month-1 cohorts had.

This is the **hardest pattern to detect** in the analyses because:
1. The signal is small (10% over 24 months).
2. It's heavily confounded with right-censoring — later cohorts haven't had
   time to churn yet, so they look superficially "better" in raw retention.

The correct way to detect it is via hazard-rate analysis (churns per
account-month), which controls for observation time. The Phase 1 validation
showed it crisply: 0.055 → 0.061 hazard across the cohort sequence. Most
cohort-summary visualizations won't show it — that's by design, to give
analysts something subtle to find.

## How the five patterns interact

The lifetime multipliers compose multiplicatively:

```
effective_scale = tier_scale
                × channel_multiplier
                × cohort_quality_multiplier
                × quarter_penalty
                × (early_integration_boost if applicable else 1)
```

A Q4 Enterprise outbound-sales account that integrated early has effective
scale `1100 × 1.25 × cohort_drift × 0.85 × 1.40 ≈ 1310`. A Q4 Starter
paid_search account that never integrated has `280 × 1.00 × cohort_drift ×
0.85 × 1.0 ≈ 238`. Median lifetimes differ by 5×.

This composability is what makes the dataset honest: no single factor
dominates everything, and downstream analyses have to actually disentangle
them (which is the whole point of the analyses layer).

## Right-censoring — the under-appreciated complication

At the analysis_end_date (2026-05-01), any account whose Weibull-sampled
lifetime extended past the end is recorded with `is_churned=False`. This is
**right-censoring**, the same mechanism that makes survival analysis (Kaplan-
Meier, Cox PH) necessary in the first place.

Two practical consequences for this dataset:

1. **Engineered effects look smaller in raw retention than in underlying
   lifetimes** — exactly the point above re: 25% lifetime boost → 7%
   retention advantage. This makes Kaplan-Meier on the analysis side
   genuinely useful, not just decorative.
2. **Late cohorts look "better" than early ones in any age-window-based
   metric** purely because there's less time to observe their churns. The
   `fct_retention_curves` model handles this by pinning the denominator to
   the original cohort size and **omitting** cells where the full observation
   window isn't available.

## What I'd change about the generator

* The **event-decay-before-churn** logic (`build_events` line ~440) uses a
  rejection-sampling-style approach that's a bit hacky. A proper inhomogeneous
  Poisson process with an explicit decaying intensity function would be cleaner.
* **MRR drift** between subscription periods is uniform-jitter rather than
  modeled as discrete pricing changes; in real data you'd see step-change
  jumps from plan upgrades, not gentle Brownian-style drift.
* **Industry, country, and employee_band currently have no causal effect** on
  retention. Adding even a small effect (e.g. SaaS-industry accounts retain
  better) would give analysts an extra dimension to discover. I left them
  noise-only for now to keep the engineered-effect space small enough that
  every analysis can find every pattern.
