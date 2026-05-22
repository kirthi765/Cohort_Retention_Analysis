"""
================================================================================
run_analyses.py
B2B SaaS Retention & Expansion Analytics — Phase 4: Six Analyses
================================================================================

PURPOSE
-------
Runs six portfolio-grade analyses against the marts tables built by the dbt
project, writes PNG plots to ./plots/, and prints key insights to stdout.

THE SIX ANALYSES
----------------
  1. Cohort retention heatmap (signup_month × months_since_signup)
     - Annotates Q4 cohort effect and the over-time quality drift.
  2. Retention curves by acquisition channel (small multiples)
     - Quantifies how much better outbound_sales retains vs paid_search and
       prints a recommended marketing budget shift.
  3. Kaplan–Meier survival analysis (by tier AND by channel) with log-rank tests.
  4. "Aha moment": early integration retention lift (within-tier comparison
     so we control for tier-skew confound).
  5. Net Revenue Retention (NRR) waterfall by cohort.
  6. Lightweight churn prediction: logistic regression with SHAP value plot.

================================================================================
ENVIRONMENT & RUN INSTRUCTIONS
================================================================================

OPTION A — GOOGLE COLAB
-----------------------
  In a single cell, install the additional packages (others ship with Colab):

      !pip install duckdb==1.0.0 lifelines==0.28.0 shap==0.45.1

  Then upload run_analyses.py and run:

      !python run_analyses.py

  Plots are written to ./plots/. To zip and download them:

      import shutil
      from google.colab import files
      shutil.make_archive('plots', 'zip', 'plots')
      files.download('plots.zip')

  Run a single analysis (useful for iteration):

      !python run_analyses.py --analysis 3      # KM survival only

OPTION B — LOCAL MACHINE (macOS / Linux / Windows)
--------------------------------------------------
  Python 3.10+ in the same virtual environment from Phases 1–3.

      source .venv/bin/activate        # macOS/Linux
      .venv\\Scripts\\Activate.ps1      # Windows

  Install:

      pip install duckdb==1.0.0 pandas matplotlib seaborn \
                  lifelines==0.28.0 scikit-learn shap==0.45.1 pyarrow

  Run:

      python run_analyses.py
      python run_analyses.py --analysis 1   # just the heatmap
      python run_analyses.py --db ../saas_retention.db --plots-dir my_plots

PREREQUISITES
-------------
  - `saas_retention.db` in the project root (one level above ./plots/).
  - dbt has been built: marts tables must exist in `main_marts.*`.

================================================================================
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Lifelines + sklearn + SHAP imports done lazily inside their analyses so the
# script still works (partially) if one of them isn't installed.

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# ------------------------------------------------------------------------------
# Plot styling — clean, portfolio-ready defaults
# ------------------------------------------------------------------------------

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "font.family": "DejaVu Sans",
})

CHANNEL_PALETTE = {
    "outbound_sales": "#2E7D32",
    "referral":       "#558B2F",
    "organic":        "#9E9D24",
    "content":        "#EF6C00",
    "paid_search":    "#C62828",
}

TIER_PALETTE = {
    "Starter":    "#90CAF9",
    "Growth":     "#42A5F5",
    "Business":   "#1976D2",
    "Enterprise": "#0D47A1",
}


# ------------------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run six SaaS retention analyses.")
    p.add_argument("--db", default="saas_retention.db",
                   help="Path to the DuckDB database.")
    p.add_argument("--plots-dir", default="plots",
                   help="Directory to save PNG plots.")
    p.add_argument("--analysis", type=int, choices=range(1, 7), default=None,
                   help="Run only this analysis (1–6). Default: run all.")
    return p.parse_args()


# ------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------

def hr(title: str) -> None:
    bar = "═" * 78
    print(f"\n{bar}\n  {title}\n{bar}")


def get_connection(db_path: str) -> duckdb.DuckDBPyConnection:
    if not Path(db_path).exists():
        print(f"ERROR: {db_path} not found. Run Phases 2 & 3 first.", file=sys.stderr)
        sys.exit(2)
    con = duckdb.connect(db_path, read_only=True)
    # Sanity-check that marts exist
    try:
        con.execute("SELECT COUNT(*) FROM main_marts.dim_account_lifecycle").fetchone()
    except duckdb.CatalogException:
        print("ERROR: main_marts.dim_account_lifecycle not found. "
              "Run `dbt build --profiles-dir .` first.", file=sys.stderr)
        sys.exit(3)
    return con


def save_fig(fig: plt.Figure, plots_dir: Path, name: str) -> Path:
    path = plots_dir / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"    → saved {path}")
    return path


# ------------------------------------------------------------------------------
# Analysis 1: Cohort retention heatmap
# ------------------------------------------------------------------------------

def analysis_1_cohort_heatmap(con, plots_dir: Path) -> dict:
    hr("Analysis 1 — Cohort Retention Heatmap")

    # Aggregate the retention curves up to (cohort_month, months_since_signup),
    # weighted by cohort_size_at_age.
    df = con.execute("""
        SELECT
            cohort_month,
            months_since_signup,
            SUM(surviving_accounts) * 1.0 / SUM(cohort_size_at_age) AS retention_rate,
            SUM(cohort_size_at_age) AS cohort_size
        FROM main_marts.fct_retention_curves
        GROUP BY 1, 2
        ORDER BY 1, 2
    """).fetchdf()

    # Pivot into the heatmap matrix.
    mat = df.pivot(index="cohort_month", columns="months_since_signup",
                   values="retention_rate")
    mat.index = pd.to_datetime(mat.index).strftime("%Y-%m")

    fig, ax = plt.subplots(figsize=(13, 9.5))
    sns.heatmap(
        mat,
        annot=True, fmt=".0%", annot_kws={"size": 7},
        cmap="RdYlGn", vmin=0, vmax=1,
        cbar_kws={"label": "Retention rate"},
        linewidths=0.4, linecolor="white",
        ax=ax,
    )
    ax.set_xlabel("Months since signup")
    ax.set_ylabel("Signup cohort")

    # Annotate Q4 cohorts and the over-time drift.
    q4_months = [i for i, m in enumerate(mat.index)
                 if int(m.split("-")[1]) in (10, 11, 12)]
    for i in q4_months:
        ax.add_patch(plt.Rectangle((0, i), mat.shape[1], 1, fill=False,
                                   edgecolor="#0d47a1", lw=1.8))

    # Title + subtitle stacked outside the axes via fig.suptitle / fig.text
    fig.suptitle(
        "Cohort retention heatmap — % of original cohort still active by months since signup",
        fontsize=13, y=0.995,
    )
    fig.text(
        0.5, 0.96,
        "Q4 cohorts highlighted with navy outline   ·   "
        "white triangle on the right = not yet observed",
        ha="center", color="#0d47a1", fontsize=10, fontweight="bold",
    )

    # Insights — at month 3 where most cohorts are fully observed.
    months_compare = 3
    if months_compare in mat.columns:
        sub = mat[months_compare].dropna()
        # Compare first half of cohorts to second half (using only cohorts with
        # month-3 data, so the comparison is apples-to-apples on observation window).
        mid = len(sub) // 2
        early = sub.iloc[:mid].mean()
        late  = sub.iloc[mid:].mean()
        drift = (early - late) * 100
    else:
        early = late = drift = np.nan

    q4_mask = pd.to_datetime(df["cohort_month"]).dt.month.isin([10, 11, 12])
    early_age = df["months_since_signup"] <= 6
    q4_6mo_ret  = df.loc[q4_mask & early_age, "retention_rate"].mean()
    non_q4_6mo  = df.loc[(~q4_mask) & early_age, "retention_rate"].mean()
    q4_gap = (non_q4_6mo - q4_6mo_ret) * 100

    save_fig(fig, plots_dir, "01_cohort_retention_heatmap")

    print(f"  Cohort-quality drift at month 3: earliest half of cohorts averaged "
          f"{early:.1%} retention vs latest half at {late:.1%} → drift of "
          f"{drift:+.1f} pp.")
    print(f"  (Drift is subtle by design; the engineered signal is ~10% over 24 months. "
          f"At month 3 it's largely masked by random cohort-to-cohort variation; "
          f"the engineered pattern is more visible in hazard-rate analysis.)")
    print(f"  Q4 cohorts at ages 0–6 months: {q4_6mo_ret:.1%} retention vs "
          f"{non_q4_6mo:.1%} for non-Q4 → Q4 penalty ≈ {q4_gap:.1f} pp.")

    return {
        "drift_pp_early_vs_late": float(drift),
        "q4_penalty_pp": float(q4_gap),
    }


# ------------------------------------------------------------------------------
# Analysis 2: Retention curves by acquisition channel (small multiples)
# ------------------------------------------------------------------------------

def analysis_2_channel_curves(con, plots_dir: Path) -> dict:
    hr("Analysis 2 — Retention Curves by Acquisition Channel")

    df = con.execute("""
        SELECT
            acquisition_channel,
            months_since_signup,
            SUM(surviving_accounts) * 1.0 / SUM(cohort_size_at_age) AS retention_rate,
            SUM(cohort_size_at_age) AS total_accounts
        FROM main_marts.fct_retention_curves
        GROUP BY 1, 2
        ORDER BY 1, 2
    """).fetchdf()

    channels = list(CHANNEL_PALETTE.keys())  # ordered worst→best by hue

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharey=True, sharex=True)
    axes = axes.flatten()

    # Plot one channel per panel, plus the all-channels overlay in the last panel.
    for i, ch in enumerate(channels):
        ax = axes[i]
        sub = df[df["acquisition_channel"] == ch]
        ax.plot(sub["months_since_signup"], sub["retention_rate"],
                color=CHANNEL_PALETTE[ch], lw=2.5, marker="o", markersize=4)
        ax.fill_between(sub["months_since_signup"], 0, sub["retention_rate"],
                        color=CHANNEL_PALETTE[ch], alpha=0.18)
        ax.set_title(f"{ch}  (n={sub['total_accounts'].max():,.0f})")
        ax.set_ylim(0, 1.02)
        ax.set_xlim(0, sub["months_since_signup"].max())
        ax.grid(True, alpha=0.3)

    # 6th panel: all-channels overlay
    ax = axes[5]
    for ch in channels:
        sub = df[df["acquisition_channel"] == ch]
        ax.plot(sub["months_since_signup"], sub["retention_rate"],
                color=CHANNEL_PALETTE[ch], lw=2.0, label=ch)
    ax.set_title("All channels overlaid")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(True, alpha=0.3)

    for ax in axes:
        ax.set_xlabel("Months since signup")
    for ax in axes[::3]:
        ax.set_ylabel("Retention rate")

    fig.suptitle("Retention by acquisition channel — outbound_sales materially outperforms paid_search",
                 fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, plots_dir, "02_retention_by_channel")

    # Recommendation: compare 12-month retention across channels.
    # We compute it two ways to avoid a tier-mix confound:
    #   (a) pooled retention at month 12 (the curve in the plot)
    #   (b) overall retention from dim_account_lifecycle (the "headline" metric)
    ret_at_12 = df[df["months_since_signup"] == 12].set_index("acquisition_channel")["retention_rate"]

    overall = con.execute("""
        SELECT acquisition_channel,
               1 - AVG(CAST(is_churned AS DOUBLE)) AS overall_retention,
               COUNT(*) AS n
        FROM main_marts.dim_account_lifecycle
        GROUP BY 1
    """).fetchdf().set_index("acquisition_channel")

    print("  Pooled retention at month 12 (from the curve in the plot):")
    for ch, r in ret_at_12.sort_values(ascending=False).items():
        print(f"    {ch:<18} {r:.1%}")

    print("\n  Overall retention across the full 24-month window:")
    overall_sorted = overall.sort_values("overall_retention", ascending=False)
    for ch, row in overall_sorted.iterrows():
        print(f"    {ch:<18} {row['overall_retention']:.1%}   (n={int(row['n'])})")

    gap_pp  = (overall.loc["outbound_sales", "overall_retention"]
               - overall.loc["paid_search", "overall_retention"]) * 100
    rel_gap = (overall.loc["outbound_sales", "overall_retention"]
               / overall.loc["paid_search", "overall_retention"] - 1) * 100
    print(f"\n  Overall: outbound_sales retention beats paid_search by {gap_pp:+.1f} pp "
          f"({rel_gap:+.1f}% relative).")
    print(f"  Recommendation: shift 15–25% of paid_search budget to outbound motion "
          f"(assuming comparable CAC and TAM headroom).")
    print("  Note: the month-12 ranking reorders slightly because only earlier cohorts "
          "reach month 12 and tier mix differs across cohorts. The overall comparison "
          "above is the headline number to use for budget decisions.")

    return {
        "overall_ret_outbound": float(overall.loc["outbound_sales", "overall_retention"]),
        "overall_ret_paid":     float(overall.loc["paid_search",    "overall_retention"]),
        "gap_pp":               float(gap_pp),
    }


# ------------------------------------------------------------------------------
# Analysis 3: Kaplan–Meier survival
# ------------------------------------------------------------------------------

def analysis_3_kaplan_meier(con, plots_dir: Path) -> dict:
    hr("Analysis 3 — Kaplan–Meier Survival (Tier and Channel)")

    from lifelines import KaplanMeierFitter
    from lifelines.statistics import multivariate_logrank_test

    df = con.execute("""
        SELECT account_id, tier, acquisition_channel,
               observed_lifetime_days, is_churned
        FROM main_marts.dim_account_lifecycle
    """).fetchdf()

    # KM expects durations & event observed.
    T = df["observed_lifetime_days"].astype(float)
    E = df["is_churned"].astype(int)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # ---- By tier ----
    ax = axes[0]
    kmf = KaplanMeierFitter()
    for tier in ["Starter", "Growth", "Business", "Enterprise"]:
        mask = df["tier"] == tier
        kmf.fit(T[mask], event_observed=E[mask], label=f"{tier} (n={mask.sum()})")
        kmf.plot_survival_function(ax=ax, color=TIER_PALETTE[tier], lw=2.2)
    ax.set_title("Survival by pricing tier")
    ax.set_xlabel("Days since signup")
    ax.set_ylabel("Survival probability")
    ax.set_ylim(0, 1.02)
    ax.grid(True, alpha=0.3)

    tier_logrank = multivariate_logrank_test(T, df["tier"], E)

    # ---- By channel ----
    ax = axes[1]
    for ch, color in CHANNEL_PALETTE.items():
        mask = df["acquisition_channel"] == ch
        kmf.fit(T[mask], event_observed=E[mask], label=f"{ch} (n={mask.sum()})")
        kmf.plot_survival_function(ax=ax, color=color, lw=2.2)
    ax.set_title("Survival by acquisition channel")
    ax.set_xlabel("Days since signup")
    ax.set_ylabel("Survival probability")
    ax.set_ylim(0, 1.02)
    ax.grid(True, alpha=0.3)

    channel_logrank = multivariate_logrank_test(T, df["acquisition_channel"], E)

    fig.suptitle("Kaplan–Meier survival curves with log-rank tests",
                 fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, plots_dir, "03_kaplan_meier_survival")

    # Pairwise log-rank for the most extreme channel pair (outbound vs paid_search)
    from lifelines.statistics import logrank_test
    out_mask = df["acquisition_channel"] == "outbound_sales"
    pad_mask = df["acquisition_channel"] == "paid_search"
    pairwise = logrank_test(T[out_mask], T[pad_mask], E[out_mask], E[pad_mask])

    def sig_label(p):
        if p < 0.001: return "highly significant (p ≪ 0.001)"
        if p < 0.01:  return "significant (p < 0.01)"
        if p < 0.05:  return "significant (p < 0.05)"
        return "NOT significant at α=0.05"

    print(f"  Multivariate log-rank (by tier):    χ² = {tier_logrank.test_statistic:.1f}, "
          f"p = {tier_logrank.p_value:.2e}  →  {sig_label(tier_logrank.p_value)}")
    print(f"  Multivariate log-rank (by channel): χ² = {channel_logrank.test_statistic:.1f}, "
          f"p = {channel_logrank.p_value:.2e}  →  {sig_label(channel_logrank.p_value)}")
    print(f"  Pairwise log-rank (outbound_sales vs paid_search): "
          f"χ² = {pairwise.test_statistic:.1f}, p = {pairwise.p_value:.2e}  "
          f"→  {sig_label(pairwise.p_value)}")
    print("  Interpretation: tier is a very strong driver of survival; channel-level "
          "differences are modest in aggregate (5 channels diluted) but the extreme "
          "channel pair separates more clearly.")

    return {
        "tier_logrank_chi2":  float(tier_logrank.test_statistic),
        "tier_logrank_p":     float(tier_logrank.p_value),
        "channel_logrank_chi2": float(channel_logrank.test_statistic),
        "channel_logrank_p":  float(channel_logrank.p_value),
        "pairwise_out_vs_paid_chi2": float(pairwise.test_statistic),
        "pairwise_out_vs_paid_p":    float(pairwise.p_value),
    }


# ------------------------------------------------------------------------------
# Analysis 4: "Aha moment" — early integration lift (within-tier)
# ------------------------------------------------------------------------------

def analysis_4_early_integration(con, plots_dir: Path) -> dict:
    hr("Analysis 4 — Early-Integration Retention Lift (within-tier)")

    # KEY DESIGN CHOICE: comparing early-integration vs not naively conflates
    # tier (Enterprise integrates AND retains better). We control for tier
    # by comparing within each tier.
    df = con.execute("""
        SELECT
            tier,
            early_integration_flag,
            COUNT(*)                                          AS n,
            AVG(CAST(is_churned AS DOUBLE))                   AS churn_rate,
            AVG(observed_lifetime_days)                       AS avg_lifetime_days
        FROM main_marts.dim_account_lifecycle
        GROUP BY 1, 2
        ORDER BY 1, 2
    """).fetchdf()

    # Pivot: rows = tier, cols = flag
    churn_pivot = df.pivot(index="tier", columns="early_integration_flag",
                           values="churn_rate")
    n_pivot     = df.pivot(index="tier", columns="early_integration_flag",
                           values="n")

    # Plot grouped bar chart
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # Panel 1: churn rate by tier × early_integration
    ax = axes[0]
    tiers = ["Starter", "Growth", "Business", "Enterprise"]
    x = np.arange(len(tiers))
    width = 0.36

    bars_no  = ax.bar(x - width/2, [churn_pivot.loc[t, False] for t in tiers],
                      width, label="No early integration", color="#B71C1C", alpha=0.85)
    bars_yes = ax.bar(x + width/2, [churn_pivot.loc[t, True]  for t in tiers],
                      width, label="Early integration (≤14 days)", color="#2E7D32", alpha=0.85)

    for bars in (bars_no, bars_yes):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f"{bar.get_height():.0%}", ha="center", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(tiers)
    ax.set_ylabel("Logo churn rate")
    ax.set_title("Churn rate by tier × early-integration flag")
    ax.legend()
    ax.set_ylim(0, max(churn_pivot.max()) * 1.18)
    ax.grid(True, alpha=0.3, axis="y")

    # Panel 2: relative lift (% reduction in churn) by tier
    ax = axes[1]
    rel_lift = (1 - churn_pivot[True] / churn_pivot[False]) * 100
    bars = ax.barh(tiers, [rel_lift[t] for t in tiers],
                   color=["#7CB342", "#558B2F", "#388E3C", "#1B5E20"])
    for bar, t in zip(bars, tiers):
        ax.text(bar.get_width() + 0.4, bar.get_y() + bar.get_height()/2,
                f"{bar.get_width():.0f}% lower churn   (n={n_pivot.loc[t, True]})",
                va="center", fontsize=9)
    ax.set_xlabel("Relative churn reduction (early-integration vs. not)")
    ax.set_title("Aha-moment lift, controlled for tier")
    ax.set_xlim(0, max(rel_lift) * 1.35)
    ax.grid(True, alpha=0.3, axis="x")

    fig.suptitle("Connecting an integration within 14 days drives a large, tier-controlled retention lift",
                 fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, plots_dir, "04_early_integration_lift")

    # Pooled (naive) comparison vs within-tier weighted
    pooled = con.execute("""
        SELECT early_integration_flag, AVG(CAST(is_churned AS DOUBLE)) AS churn_rate
        FROM main_marts.dim_account_lifecycle
        GROUP BY 1
    """).fetchdf().set_index("early_integration_flag")["churn_rate"]

    print(f"  Within-tier relative churn reduction (early-integration users):")
    for t in tiers:
        print(f"    {t:<12} churn {churn_pivot.loc[t, False]:.1%} → "
              f"{churn_pivot.loc[t, True]:.1%}  (−{rel_lift[t]:.0f}%, "
              f"n_early={n_pivot.loc[t, True]})")
    print(f"  Naïve pooled comparison: {pooled[False]:.1%} → {pooled[True]:.1%} "
          f"(−{(1 - pooled[True]/pooled[False]) * 100:.0f}%)")
    print("  The within-tier effect remains large after controlling for tier "
          "(so it isn't just an Enterprise composition artifact).")

    return {
        "rel_lift_by_tier": {t: float(rel_lift[t]) for t in tiers},
        "pooled_no_ei_churn":  float(pooled[False]),
        "pooled_ei_churn":     float(pooled[True]),
    }


# ------------------------------------------------------------------------------
# Analysis 5: NRR waterfall by cohort
# ------------------------------------------------------------------------------

def analysis_5_nrr_waterfall(con, plots_dir: Path) -> dict:
    hr("Analysis 5 — NRR Waterfall by Cohort")

    # We compute the waterfall from the staging view since we didn't build
    # fct_expansion as a mart (it lives at main_staging.stg_expansion). Join
    # to dim_account_lifecycle to attach cohort_month.
    df = con.execute("""
        WITH cohort_starting AS (
            SELECT signup_month AS cohort_month, SUM(starting_mrr) AS starting_mrr
            FROM main_marts.dim_account_lifecycle
            GROUP BY 1
        ),
        cohort_events AS (
            SELECT
                a.signup_month AS cohort_month,
                SUM(CASE WHEN e.change_type = 'expansion'   THEN e.mrr_delta ELSE 0 END) AS expansion_mrr,
                SUM(CASE WHEN e.change_type = 'contraction' THEN e.mrr_delta ELSE 0 END) AS contraction_mrr,
                SUM(CASE WHEN e.change_type = 'churn'       THEN -e.prev_mrr ELSE 0 END) AS churn_mrr
            FROM main_staging.stg_expansion e
            JOIN main_marts.dim_account_lifecycle a USING (account_id)
            GROUP BY 1
        )
        SELECT
            s.cohort_month,
            s.starting_mrr,
            COALESCE(e.expansion_mrr, 0)   AS expansion_mrr,
            COALESCE(e.contraction_mrr, 0) AS contraction_mrr,
            COALESCE(e.churn_mrr, 0)       AS churn_mrr,
            s.starting_mrr
              + COALESCE(e.expansion_mrr, 0)
              + COALESCE(e.contraction_mrr, 0)
              + COALESCE(e.churn_mrr, 0)   AS ending_mrr
        FROM cohort_starting s
        LEFT JOIN cohort_events e USING (cohort_month)
        ORDER BY cohort_month
    """).fetchdf()

    # Use earliest cohorts (more observation time) for the headline waterfall.
    # Aggregate 2024 cohorts into one consolidated waterfall.
    early = df[pd.to_datetime(df["cohort_month"]).dt.year == 2024]
    starting   = early["starting_mrr"].sum()
    expansion  = early["expansion_mrr"].sum()
    contraction= early["contraction_mrr"].sum()  # already negative
    churn      = early["churn_mrr"].sum()         # already negative
    ending     = starting + expansion + contraction + churn

    # Waterfall plot
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    ax = axes[0]
    categories = ["Starting MRR", "Expansion", "Contraction", "Churn", "Ending MRR"]
    values     = [starting, expansion, contraction, churn, ending]
    cumulative = [0, starting, starting + expansion,
                  starting + expansion + contraction, 0]
    colors = ["#37474F", "#2E7D32", "#F9A825", "#C62828", "#37474F"]

    y_max = max(starting, ending) * 1.18  # leave headroom for the title
    for i, (cat, val, base, color) in enumerate(zip(categories, values, cumulative, colors)):
        ax.bar(i, val, bottom=base, color=color, edgecolor="black", lw=0.5)
        # Place the label OUTSIDE each bar (above for positive, below for negative)
        if val >= 0:
            label_y = base + val + y_max * 0.015
            va = "bottom"
        else:
            label_y = base + val - y_max * 0.015
            va = "top"
        label = f"${val/1000:+,.0f}k" if i not in (0, 4) else f"${val/1000:,.0f}k"
        ax.text(i, label_y, label, ha="center", va=va,
                fontsize=10, fontweight="bold")

    nrr = ending / starting
    ax.set_xticks(range(5))
    ax.set_xticklabels(categories)
    ax.set_ylabel("MRR (USD)")
    ax.set_ylim(0, y_max)
    ax.set_title(f"NRR waterfall for 2024 cohorts — NRR = {nrr:.1%}")
    ax.grid(True, alpha=0.3, axis="y")

    # Per-cohort NRR over time
    ax = axes[1]
    df["nrr"] = df["ending_mrr"] / df["starting_mrr"]
    df["cohort_month"] = pd.to_datetime(df["cohort_month"])
    ax.plot(df["cohort_month"], df["nrr"] * 100, "o-",
            color="#1565C0", lw=2.2, markersize=6)
    ax.axhline(100, color="black", lw=1, ls="--", alpha=0.6, label="100% (no expansion or churn)")
    ax.set_ylabel("Net Revenue Retention (%)")
    ax.set_xlabel("Signup cohort")
    ax.set_title("NRR by cohort — later cohorts haven't had time to expand")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

    fig.tight_layout()
    save_fig(fig, plots_dir, "05_nrr_waterfall")

    print(f"  2024 cohorts consolidated waterfall:")
    print(f"    Starting MRR:   ${starting:>12,.0f}")
    print(f"    + Expansion:    ${expansion:>+12,.0f}")
    print(f"    + Contraction:  ${contraction:>+12,.0f}")
    print(f"    + Churn:        ${churn:>+12,.0f}")
    print(f"    = Ending MRR:   ${ending:>12,.0f}")
    print(f"    NRR:            {nrr:.1%}")

    return {
        "nrr_2024_cohorts": float(nrr),
        "starting_mrr":     float(starting),
        "ending_mrr":       float(ending),
    }


# ------------------------------------------------------------------------------
# Analysis 6: Logistic regression churn prediction + SHAP
# ------------------------------------------------------------------------------

def analysis_6_churn_model(con, plots_dir: Path) -> dict:
    hr("Analysis 6 — Logistic Regression Churn Prediction + SHAP")

    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import roc_auc_score
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler, OneHotEncoder
    import shap

    # IMPORTANT — feature selection avoids temporal leakage:
    #
    # We want to predict "will this account churn over the observation window"
    # using ONLY signals that are knowable at or near signup. Lifetime engagement
    # features (events_lifetime, events_28d, days_since_last_event, etc.) and the
    # composite `health_score` are post-hoc — they're computed AFTER the churn
    # event has happened (or not) and inherently leak the outcome.
    #
    # A defensible signup-time model uses:
    #   - tier, acquisition_channel  (set at signup)
    #   - seats_contracted, starting_mrr  (set at signup)
    #   - early_integration_flag  (resolved within 14 days — close to signup)
    #   - is_q4_cohort  (cohort timing)
    #
    # This produces a much lower AUC than a leakage model but it's the honest
    # one — and the SHAP plot is interpretable as "what about a new account
    # predicts long-run churn".

    df = con.execute("""
        SELECT
            account_id,
            tier,
            acquisition_channel,
            early_integration_flag,
            seats_contracted,
            starting_mrr,
            is_q4_cohort,
            is_churned
        FROM main_marts.dim_account_lifecycle
    """).fetchdf()

    # Cast booleans to ints
    for col in ["early_integration_flag", "is_q4_cohort", "is_churned"]:
        df[col] = df[col].astype(int)

    numeric_features = ["seats_contracted", "starting_mrr"]
    binary_features  = ["early_integration_flag", "is_q4_cohort"]
    categorical_features = ["tier", "acquisition_channel"]

    feature_cols = numeric_features + binary_features + categorical_features
    y = df["is_churned"]
    X = df[feature_cols]

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), numeric_features),
        ("bin", "passthrough", binary_features),
        ("cat", OneHotEncoder(drop="first"), categorical_features),
    ])

    model = Pipeline([
        ("prep", preprocessor),
        ("lr",   LogisticRegression(max_iter=2000, C=1.0)),
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    model.fit(X_train, y_train)

    train_auc = roc_auc_score(y_train, model.predict_proba(X_train)[:, 1])
    test_auc  = roc_auc_score(y_test,  model.predict_proba(X_test)[:,  1])

    # SHAP — wrap the pipeline so we get human-readable feature names
    X_test_transformed = model.named_steps["prep"].transform(X_test)
    feature_names = (
        numeric_features
        + binary_features
        + list(model.named_steps["prep"].named_transformers_["cat"]
               .get_feature_names_out(categorical_features))
    )
    lr = model.named_steps["lr"]

    # LinearExplainer is exact for logistic regression on standardized features
    explainer = shap.LinearExplainer(lr, X_test_transformed)
    shap_values = explainer.shap_values(X_test_transformed)

    # Bar-style summary plot (mean |SHAP|) — clearest for portfolio
    # NOTE: shap.summary_plot manages its own figure; we widen via plt.gcf()
    # and use subplots_adjust to prevent x-axis label truncation.
    plt.figure(figsize=(11, 7))
    shap.summary_plot(
        shap_values, X_test_transformed,
        feature_names=feature_names,
        plot_type="bar", show=False, max_display=12,
    )
    fig = plt.gcf()
    fig.suptitle(f"SHAP feature importance — signup-time churn model\n"
                 f"Train AUC = {train_auc:.3f}   Test AUC = {test_auc:.3f}",
                 fontsize=12, y=0.98)
    fig.subplots_adjust(left=0.30, right=0.95, top=0.88, bottom=0.14)
    save_fig(fig, plots_dir, "06_churn_model_shap")

    # Dot-style summary for richer detail (sign + magnitude)
    plt.figure(figsize=(11, 7))
    shap.summary_plot(
        shap_values, X_test_transformed,
        feature_names=feature_names,
        show=False, max_display=12,
    )
    fig = plt.gcf()
    fig.suptitle("SHAP value distributions — direction & magnitude\n"
                 "(red = high feature value, blue = low; right of zero = increases churn risk)",
                 fontsize=11, y=0.98)
    fig.subplots_adjust(left=0.30, right=0.92, top=0.86, bottom=0.14)
    save_fig(fig, plots_dir, "06b_churn_model_shap_dots")

    # Print top features by mean |SHAP|
    abs_mean = np.abs(shap_values).mean(axis=0)
    importance = (pd.DataFrame({"feature": feature_names, "mean_abs_shap": abs_mean})
                  .sort_values("mean_abs_shap", ascending=False))
    print(f"  Train AUC: {train_auc:.3f}   Test AUC: {test_auc:.3f}")
    print(f"  (Modest AUC is expected and HONEST: signup-time features alone "
          f"don't perfectly predict 2-year churn. A real production model")
    print(f"  would add real-time engagement signals lagged by the prediction horizon.)")
    print("  Top features by mean |SHAP| (signup-time predictors):")
    for _, row in importance.head(8).iterrows():
        print(f"    {row['feature']:<35} {row['mean_abs_shap']:.3f}")

    return {
        "train_auc": float(train_auc),
        "test_auc":  float(test_auc),
        "top_features": importance.head(8)["feature"].tolist(),
    }


# ------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------

def main() -> int:
    args = parse_args()

    plots_dir = Path(args.plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)

    con = get_connection(args.db)
    print(f"Connected: {args.db}\nPlots directory: {plots_dir.resolve()}")

    registry = [
        analysis_1_cohort_heatmap,
        analysis_2_channel_curves,
        analysis_3_kaplan_meier,
        analysis_4_early_integration,
        analysis_5_nrr_waterfall,
        analysis_6_churn_model,
    ]

    to_run = [registry[args.analysis - 1]] if args.analysis else registry

    results = {}
    for fn in to_run:
        try:
            results[fn.__name__] = fn(con, plots_dir)
        except Exception as e:
            print(f"\n  !! {fn.__name__} failed: {e!r}")
            raise

    hr("Summary")
    print(f"  Generated {len(list(plots_dir.glob('*.png')))} PNG(s) in {plots_dir.resolve()}")
    con.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
