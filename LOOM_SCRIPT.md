# Loom walkthrough script — 3 minutes

**Total target length: 3:00. Hard cap at 3:30.**

This script is written to be *spoken*, not read. Em-dashes are pause cues.
Things in `[brackets]` are screen-share instructions, not speech.

---

## 00:00 — 00:20 · Opening (talk to the screen with project README open)

> "Hi — this is a portfolio project called *B2B SaaS Retention and Expansion
> Analytics*. The short version: I built an end-to-end analytics engineering
> pipeline on 24 months of synthetic SaaS data — about 4,000 accounts, 5.5
> million events — to demonstrate cohort retention analysis, churn
> diagnostics, and the dbt + DuckDB workflow."

> "Let me show you the architecture, then walk through the three pieces I
> think are most interesting."

[Scroll to the Mermaid architecture diagram in README.]

## 00:20 — 00:45 · Architecture (architecture diagram in view)

> "There are five layers. A Python data generator produces five CSVs.
> `load_to_duckdb.py` ingests them into a local DuckDB warehouse with 33
> validation checks. A dbt project transforms raw tables through staging,
> intermediate, and marts layers with 107 data tests. Then on top of the
> marts I built six Python analyses and a four-persona Streamlit dashboard."

> "All of it runs on a laptop in under five minutes. No cloud anything."

## 00:45 — 01:30 · The dbt project + a bug it caught (open dbt docs)

[Open `dbt/target/index.html` in a browser tab.]

> "This is the dbt docs site. Eight models, 107 data tests. What I want to
> show you is one specific test that caught a real bug during development."

[Navigate to the `fct_retention_curves` model.]

> "This model produces the classic cohort retention triangle. I wrote a
> singular dbt test asserting that retention rates should be monotonically
> non-increasing as cohorts age — accounts can't un-churn."

[Open `tests/retention_curve_monotonic.sql` in editor.]

> "The first version of the model failed this test with 51 violations. The
> bug was a denominator problem: I was filtering out unobservable cohort-age
> cells but the filter shrank the denominator faster than the numerator, so
> retention rates artificially rose at late ages."

> "The fix was to pin the denominator to the original cohort size. After the
> fix, all 51 violations resolved and the test passes."

> "The lesson is the meta-lesson: write tests for the hard invariants. The
> chart looked basically correct before the fix — I'd have shipped it without
> the test."

## 01:30 — 02:15 · One analysis I'm most proud of (run_analyses.py output)

[Open `plots/04_early_integration_lift.png` in viewer.]

> "Six analyses are in the script — survival curves, NRR waterfall, churn
> model with SHAP, and so on. The one I want to highlight is the 'aha moment'
> analysis."

> "Naïvely, accounts that connect an integration in their first 14 days churn
> at 32% versus 48% for everyone else — a 33% relative reduction. Sounds
> great as a headline."

> "But that comparison is confounded. Enterprise accounts integrate early way
> more often than Starter, and Enterprise churns less for unrelated reasons.
> So you're partly comparing 'mostly Enterprise' to 'mostly Starter'."

> "The fix is within-tier stratification — this chart. The effect survives in
> every tier, and it's *strongest* for Enterprise: a 38% relative reduction
> in churn. That tells the product team where to focus the onboarding
> integration prompt. Not just 'this works' — 'this works most for the
> biggest accounts'."

## 02:15 — 02:50 · The Streamlit dashboard (launch app)

[Switch to terminal, run `streamlit run app.py`, switch to browser.]

> "Last piece — the dashboard. Four persona views. CEO sees headline KPIs and
> the NRR waterfall."

[Click "Head of Growth" in sidebar.]

> "Growth sees channel performance with a budget-reallocation
> recommendation. The dashboard literally says: 'outbound retains at 58.6%
> versus paid_search at 54.8% — consider shifting 15 to 25% of paid_search
> spend.' That's the kind of output a stakeholder can act on."

[Click "Head of CS".]

> "CS gets a list of at-risk accounts sorted by health score, plus the
> distribution of scores so they can see if the book is bimodal."

[Click "Head of Product".]

> "Product sees the engagement signals and the early-integration aha moment
> with the within-tier breakdown we just talked about."

## 02:50 — 03:00 · Close

[Switch back to README.]

> "Everything's reproducible from a fresh clone — there's a step-by-step
> runbook in the README. The whole project, including the dbt build and the
> six analyses, runs end-to-end in about five minutes. Thanks for watching."

---

## Things to do BEFORE recording

1. [ ] Pre-run `python generate_saas_data.py`, `python load_to_duckdb.py`,
       `cd dbt && dbt build --profiles-dir . && dbt docs generate
       --profiles-dir . && cd ..`, and `python run_analyses.py` so all
       artifacts exist.
2. [ ] Start `streamlit run app.py` in a terminal and confirm it loads cleanly
       at http://localhost:8501. Keep the tab pinned.
3. [ ] Have these four tabs ready in your browser, in order:
       - README.md (rendered on GitHub)
       - dbt docs at `file:///.../dbt/target/index.html`
       - the PNG plot `plots/04_early_integration_lift.png`
       - the Streamlit dashboard
4. [ ] Open the dbt monotonicity test file in your editor so you can flip to
       it for the bug-story segment.
5. [ ] Close any other open tabs — keep the screen clean.
6. [ ] Hide notification banners (Slack / email).
7. [ ] If recording in a noisy environment, do a 10-second test recording
       first to check audio levels.

## Voice and pacing notes

* Speak slightly slower than feels natural. People watch portfolio videos at
  1.5× — pace for the 1× viewer.
* Land hard on the bug-catch story at 1:30. That's the most memorable beat.
* Don't apologize for synthetic data. Lead with the *engineering*, not the
  data.
* Don't say "um" before refusing to say "um."
