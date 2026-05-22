# What I learned analyzing 2 years of synthetic SaaS retention data

I spent the last week building an end-to-end analytics engineering project: a
synthetic B2B SaaS data generator, a DuckDB warehouse, a dbt project with 107
tests, six analyses in Python, and a Streamlit dashboard. The point was to
produce something portfolio-worthy, but the *interesting* part — the part I
want to write about — is what the project taught me about how easy it is to
get retention analytics subtly wrong.

The dataset itself doesn't matter. What matters is that I engineered five
specific patterns into the data, then tried to detect them with standard
analytics methods. The gap between "engineered effect" and "what the analysis
recovered" is where the lessons live.

## Lesson 1: Right-censoring will eat your "headline" retention metric

I engineered outbound-sales accounts to have **25% longer lifetimes** than
paid-search accounts. When I ran retention analysis, the recovered effect was
~7 percentage points — about a quarter of what I'd put in.

I spent an hour convinced I had a bug. Then I remembered censoring.

If outbound accounts live longer, more of them are still alive at the end of
the observation window, so they get recorded as "retained, observation
incomplete." Their actual long-tail churn — the part where the 25% boost
matters most — never happens within the window. The 25% lifetime advantage
gets compressed into a 7% retention advantage at the boundary.

This is exactly why survival analysis exists. Kaplan-Meier estimators don't
just give you prettier charts than `1 - churn_rate`; they're actually
recovering the unbiased survival function in the presence of censoring.

The practical implication: **if your retention dashboard shows a small
difference between two channels, the underlying effect may be considerably
larger.** Don't dismiss small headline numbers if your observation window is
shorter than typical customer lifetimes — and it almost always is.

## Lesson 2: The cohort retention triangle has a subtle denominator bug

I wrote a dbt model called `fct_retention_curves` that produces the classic
cohort retention triangle (cohort_month × months_since_signup → retention
rate). I also wrote a singular dbt test asserting that retention should be
**monotonically non-increasing** as cohort age grows: accounts can't un-churn,
so the cohort can only shrink.

The first version of the model produced 51 monotonicity violations.

The bug, in hindsight, was obvious: I was filtering out (cohort, age) cells
that fell outside the observation window — which sounds correct — but I was
also computing the denominator *from the filtered set*. So at month 24, a
cohort that originally had 8 accounts might show only 5 as "observable," with
4 of them still alive: 4/5 = 80%. Then at month 23, denominator was 8, alive
was 6: 6/8 = 75%. Retention "rose" from month 23 to month 24 because the
denominator shrank faster than the numerator.

The fix: pin the denominator to the **original cohort size** and emit cells
only where the full N-month window is fully observable for every account in
the cohort. After the fix, monotonicity tests passed.

I would not have caught this without the automated test. If I were doing this
analysis ad-hoc in a notebook, the chart would have looked basically correct
— mostly downward sloping, with a few suspicious bumps near the right edge
that I might have hand-waved as "noise."

The lesson: **the moment you can articulate a hard invariant about your data,
write the test for it.** Then trust the test more than the chart.

## Lesson 3: The "best" predictive model is usually the one with leakage

I built a logistic regression to predict churn. My first version used every
account-level feature I had: tier, channel, lifetime engagement, 28-day
engagement, days since last event, and a composite "health score." Test AUC
came in at **0.987**.

This is the number you brag about in interviews. It's also a tell.

The "engagement" features were computed over the entire observation window —
including time after the account had churned. A churned account by definition
has zero events in the 28 days before the analysis end date, because it isn't
there anymore. The features weren't predicting churn; they were *measuring*
churn through a thin disguise. The model wasn't impressive; it was tautological.

Rebuilt with only signup-time features (tier, channel, seats, MRR,
early_integration, Q4), test AUC dropped to **0.665**. Modest, even
underwhelming.

But honest. And the SHAP values were useful: tier dominates, early_integration
is the next-strongest predictor, channel matters a little. These are findings
a CS team can actually act on — they reflect real causal-ish levers, not data
artifacts.

The lesson: **for churn modeling, the right question isn't "what's my AUC?"
but "what features would I have access to at the time I'd need to make a
prediction?"** If your features post-date the event you're predicting, even
indirectly, your model is lying to you.

## Lesson 4: Logo churn isn't revenue churn — and Enterprise breaks the
correlation

I engineered Enterprise accounts to have **lower logo churn but higher
seat-level churn**. The intuition: Enterprise companies sign long contracts
(they stick around) but the seats inside them turn over (people change jobs,
teams reorganize, departments cancel licenses they don't use).

When I rolled this into the analysis, Enterprise was the most-retained tier
(16.7% logo churn) AND had double the per-user deactivation rate of every
other tier.

In a real business this means a CS team that optimizes only for logo retention
will look fantastic on the dashboard while NRR quietly bleeds out through
seat reductions inside "retained" accounts. The Enterprise success manager
celebrating their 95% logo retention number may be missing the fact that
their average contract size dropped 18% in the same period.

The lesson: **always look at logo retention and net revenue retention
side-by-side.** They're correlated in aggregate but they decouple in exactly
the segment where the money is.

## Lesson 5: "Aha moment" analyses need within-segment controls

The product team's favorite question is "what's our aha moment?" — the
behavior that, once achieved, predicts long-term retention. In this dataset,
the answer is **connecting an integration within the first 14 days**: those
accounts churn at 32% vs 48% for the rest, a 33% relative reduction.

Headline-worthy. But also misleading.

Enterprise accounts integrate early ~50% of the time; Starter accounts
integrate early ~14% of the time. Enterprise also churns way less than
Starter (16.7% vs 58.7%) for entirely unrelated reasons (longer contracts,
higher switching costs, more customization). When I compare "early
integration" to "no early integration," I'm partly comparing "mostly
Enterprise" to "mostly Starter."

The fix is the analytical move of decade: **within-segment comparison.**
Comparing early vs. late integration *within each tier* gave the same
qualitative answer (early integration helps everywhere) but very different
magnitudes (11% reduction for Growth, 38% for Enterprise). And importantly,
it makes clear which segment to invest in: the Enterprise lift dwarfs the
others, so an integration-promoting onboarding tweak pays back the most for
your biggest accounts.

The lesson: **before you trust an aha-moment statistic, ask what else
correlates with the behavior.** Then control for those things by stratifying.
If the effect survives stratification, you've found something real.

## What I'd build differently next time

* **A proper Cox proportional hazards model.** I used Kaplan-Meier for the
  survival analysis but didn't reach for Cox. Cox would have given me hazard
  ratios with confidence intervals for tier, channel, integration — which is
  the kind of output a stakeholder can actually quote in a slide.
* **A churn-prediction-with-temporal-validity dataset.** Snapshot engagement
  features as-of `signup + 30d`, predict churn over the next 5 months. That
  gives a model with no leakage AND non-trivial predictive power. Best of
  both worlds.
* **dbt snapshots.** If I want to track how an account moves between tiers
  over time, I need snapshots, not a wide dim. Future iteration.

## The metameta-lesson

Most of these lessons aren't about SaaS or retention. They're about the gap
between "ran the analysis" and "did it right." Every one of them was a
mistake I made first and corrected only because something — a unit test, a
sanity-check query, an internal sniff test — caught me. The mistakes are the
content. The polished final dashboard is just exhaust.

If you're building a portfolio project: **let your readers see the mistakes
too.** The polished version of a project hides what you actually learned.

---

*Full code, data generator, dbt project, and dashboard at
[github.com/yourname/saas-retention-analytics](https://github.com/yourname/saas-retention-analytics).*
