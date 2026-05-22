"""
================================================================================
app.py — Streamlit dashboard
B2B SaaS Retention & Expansion Analytics — Phase 5
================================================================================

Four persona views over the dbt marts:
    1. CEO              — headline KPIs (MRR, NRR, logo churn, growth)
    2. Head of Growth   — acquisition channel performance + retention by channel
    3. Head of CS       — at-risk accounts, health scores, cohort tracking
    4. Head of Product  — engagement, "aha moment" (early integration), features

PREREQUISITES
-------------
  - Python 3.10+
  - `saas_retention.db` in the same directory as this file (or pass via --db).
  - dbt has been built (main_marts.* tables exist).

INSTALL
-------
  pip install streamlit==1.36.0 duckdb==1.0.0 pandas plotly==5.22.0

RUN
---
  streamlit run app.py
  # Opens at http://localhost:8501

  # Custom DB path:
  DB_PATH=/path/to/saas_retention.db streamlit run app.py

NOTES ON COLAB
--------------
  Streamlit doesn't render directly in Colab cells. Tunnel with pyngrok:

      !pip install pyngrok streamlit==1.36.0 duckdb==1.0.0 plotly==5.22.0
      !nohup streamlit run app.py --server.port 8501 &
      from pyngrok import ngrok
      print(ngrok.connect(8501))

================================================================================
"""

from __future__ import annotations

import os
from pathlib import Path

import duckdb
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ------------------------------------------------------------------------------
# App config
# ------------------------------------------------------------------------------

DB_PATH = os.environ.get("DB_PATH", "saas_retention.db")
ANALYSIS_END = pd.Timestamp("2026-05-01")

CHANNEL_COLORS = {
    "outbound_sales": "#2E7D32",
    "referral":       "#558B2F",
    "organic":        "#9E9D24",
    "content":        "#EF6C00",
    "paid_search":    "#C62828",
}
TIER_COLORS = {
    "Starter":    "#90CAF9",
    "Growth":     "#42A5F5",
    "Business":   "#1976D2",
    "Enterprise": "#0D47A1",
}

st.set_page_config(
    page_title="SaaS Retention Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ------------------------------------------------------------------------------
# Connection + cached queries
# ------------------------------------------------------------------------------

@st.cache_resource
def get_connection() -> duckdb.DuckDBPyConnection:
    """One read-only connection per Streamlit process."""
    if not Path(DB_PATH).exists():
        st.error(
            f"Database file `{DB_PATH}` not found. Run Phases 1–3 first, "
            f"or set the DB_PATH environment variable to the correct path."
        )
        st.stop()
    con = duckdb.connect(DB_PATH, read_only=True)
    # Sanity-check that the marts exist
    try:
        con.execute("SELECT 1 FROM main_marts.dim_account_lifecycle LIMIT 1").fetchone()
    except duckdb.CatalogException:
        st.error(
            "`main_marts.dim_account_lifecycle` not found. "
            "Run `cd dbt && dbt build --profiles-dir .` first."
        )
        st.stop()
    return con


@st.cache_data(ttl=3600)
def q_accounts() -> pd.DataFrame:
    return get_connection().execute("""
        SELECT * FROM main_marts.dim_account_lifecycle
    """).fetchdf()


@st.cache_data(ttl=3600)
def q_cohorts() -> pd.DataFrame:
    return get_connection().execute("""
        SELECT * FROM main_marts.fct_account_cohorts
    """).fetchdf()


@st.cache_data(ttl=3600)
def q_retention_curves() -> pd.DataFrame:
    return get_connection().execute("""
        SELECT * FROM main_marts.fct_retention_curves
    """).fetchdf()


@st.cache_data(ttl=3600)
def q_expansion() -> pd.DataFrame:
    return get_connection().execute("""
        SELECT * FROM main_staging.stg_expansion
    """).fetchdf()


# ------------------------------------------------------------------------------
# Sidebar — global filters
# ------------------------------------------------------------------------------

def render_sidebar() -> dict:
    st.sidebar.title("📊 SaaS Retention Analytics")
    st.sidebar.caption("Synthetic 24-month B2B SaaS dataset.")

    page = st.sidebar.radio(
        "Persona view",
        ["CEO Dashboard", "Head of Growth", "Head of CS", "Head of Product"],
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader("Global filters")

    accounts = q_accounts()
    tier_options = sorted(accounts["tier"].unique().tolist())
    chan_options = sorted(accounts["acquisition_channel"].unique().tolist())

    tiers = st.sidebar.multiselect("Pricing tier", tier_options, default=tier_options)
    channels = st.sidebar.multiselect("Acquisition channel", chan_options, default=chan_options)

    st.sidebar.markdown("---")
    st.sidebar.caption(f"DB: `{DB_PATH}`")
    st.sidebar.caption(f"Analysis end: {ANALYSIS_END.date()}")

    return {"page": page, "tiers": tiers, "channels": channels}


def filter_accounts(df: pd.DataFrame, filters: dict) -> pd.DataFrame:
    return df[
        df["tier"].isin(filters["tiers"])
        & df["acquisition_channel"].isin(filters["channels"])
    ].copy()


# ------------------------------------------------------------------------------
# Page 1 — CEO Dashboard
# ------------------------------------------------------------------------------

def page_ceo(filters: dict) -> None:
    st.title("CEO Dashboard")
    st.caption("Headline retention, revenue, and growth metrics.")

    accounts = filter_accounts(q_accounts(), filters)
    expansion = q_expansion()
    expansion = expansion[expansion["account_id"].isin(accounts["account_id"])]

    total_accounts   = len(accounts)
    active_accounts  = (~accounts["is_churned"]).sum()
    logo_churn_rate  = accounts["is_churned"].mean()
    total_mrr        = accounts.loc[~accounts["is_churned"], "current_mrr"].sum()
    starting_mrr     = accounts["starting_mrr"].sum()
    expansion_mrr    = expansion.loc[expansion["change_type"] == "expansion", "mrr_delta"].sum()
    contraction_mrr  = expansion.loc[expansion["change_type"] == "contraction", "mrr_delta"].sum()
    churn_mrr        = -expansion.loc[expansion["change_type"] == "churn", "prev_mrr"].sum()
    ending_mrr       = starting_mrr + expansion_mrr + contraction_mrr + churn_mrr
    nrr              = ending_mrr / starting_mrr if starting_mrr > 0 else 0

    # KPI row
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total accounts",     f"{total_accounts:,}")
    retention_pct = (active_accounts / total_accounts) if total_accounts else 0
    c2.metric("Active accounts",    f"{active_accounts:,}",
              f"{retention_pct:.1%} retention")
    c3.metric("Logo churn rate",    f"{logo_churn_rate:.1%}" if total_accounts else "—")
    c4.metric("Current MRR",        f"${total_mrr/1000:,.0f}k")
    c5.metric("Net Revenue Retention", f"{nrr:.1%}",
              delta=f"{(nrr-1)*100:+.1f} pp vs 100%")

    st.markdown("---")

    # Account growth over time
    col_a, col_b = st.columns([2, 1])

    with col_a:
        st.subheader("Monthly account acquisitions")
        monthly = (accounts.groupby("signup_month")
                            .size().reset_index(name="new_accounts"))
        monthly["signup_month"] = pd.to_datetime(monthly["signup_month"])
        fig = px.bar(monthly, x="signup_month", y="new_accounts",
                     labels={"signup_month": "Cohort month", "new_accounts": "New accounts"})
        fig.update_layout(height=350, showlegend=False, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        st.subheader("Mix by tier")
        tier_counts = accounts["tier"].value_counts().reset_index()
        tier_counts.columns = ["tier", "n"]
        fig = px.pie(tier_counts, values="n", names="tier",
                     color="tier", color_discrete_map=TIER_COLORS, hole=0.45)
        fig.update_layout(height=350, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # NRR waterfall
    st.subheader("Net Revenue Retention waterfall")
    waterfall = go.Figure(go.Waterfall(
        measure=["absolute", "relative", "relative", "relative", "total"],
        x=["Starting MRR", "Expansion", "Contraction", "Churn", "Ending MRR"],
        y=[starting_mrr, expansion_mrr, contraction_mrr, churn_mrr, 0],
        text=[f"${v/1000:,.0f}k" for v in
              [starting_mrr, expansion_mrr, contraction_mrr, churn_mrr, ending_mrr]],
        textposition="outside",
        connector={"line": {"color": "rgb(63, 63, 63)"}},
        increasing={"marker": {"color": "#2E7D32"}},
        decreasing={"marker": {"color": "#C62828"}},
        totals={"marker": {"color": "#37474F"}},
    ))
    waterfall.update_layout(height=400, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(waterfall, use_container_width=True)


# ------------------------------------------------------------------------------
# Page 2 — Head of Growth
# ------------------------------------------------------------------------------

def page_growth(filters: dict) -> None:
    st.title("Head of Growth")
    st.caption("Acquisition channel performance and budget-allocation signals.")

    accounts = filter_accounts(q_accounts(), filters)
    curves   = q_retention_curves()
    curves   = curves[curves["tier"].isin(filters["tiers"]) &
                      curves["acquisition_channel"].isin(filters["channels"])]

    # Channel scorecard
    st.subheader("Channel scorecard")
    scorecard = (accounts.groupby("acquisition_channel")
                          .agg(accounts=("account_id", "count"),
                               churn_rate=("is_churned", "mean"),
                               avg_starting_mrr=("starting_mrr", "mean"),
                               total_starting_mrr=("starting_mrr", "sum"),
                               avg_observed_lifetime=("observed_lifetime_days", "mean"))
                          .reset_index()
                          .sort_values("churn_rate"))
    scorecard["retention_rate"] = 1 - scorecard["churn_rate"]
    scorecard_display = scorecard[["acquisition_channel", "accounts", "retention_rate",
                                    "churn_rate", "avg_starting_mrr",
                                    "total_starting_mrr", "avg_observed_lifetime"]].copy()
    scorecard_display["retention_rate"]    = scorecard_display["retention_rate"].apply(lambda x: f"{x:.1%}")
    scorecard_display["churn_rate"]        = scorecard_display["churn_rate"].apply(lambda x: f"{x:.1%}")
    scorecard_display["avg_starting_mrr"]  = scorecard_display["avg_starting_mrr"].apply(lambda x: f"${x:,.0f}")
    scorecard_display["total_starting_mrr"] = scorecard_display["total_starting_mrr"].apply(lambda x: f"${x:,.0f}")
    scorecard_display["avg_observed_lifetime"] = scorecard_display["avg_observed_lifetime"].apply(lambda x: f"{x:.0f} days")
    st.dataframe(scorecard_display, use_container_width=True, hide_index=True)

    # Retention curves by channel
    st.subheader("Retention curves by acquisition channel")
    if len(curves) > 0:
        # Aggregate surviving / cohort_size at the (channel, month) grain.
        agg = (curves.groupby(["acquisition_channel", "months_since_signup"], as_index=False)
                      .agg(surv=("surviving_accounts", "sum"),
                           cohort=("cohort_size_at_age", "sum")))
        agg["retention_rate"] = agg["surv"] / agg["cohort"]
        fig = px.line(agg, x="months_since_signup", y="retention_rate",
                      color="acquisition_channel",
                      color_discrete_map=CHANNEL_COLORS, markers=True,
                      labels={"months_since_signup": "Months since signup",
                              "retention_rate": "Retention rate"})
        fig.update_layout(height=420, yaxis_tickformat=".0%",
                          margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No data matches the current filters.")

    # Budget recommendation
    if "outbound_sales" in filters["channels"] and "paid_search" in filters["channels"]:
        out_subset = accounts[accounts["acquisition_channel"] == "outbound_sales"]
        pad_subset = accounts[accounts["acquisition_channel"] == "paid_search"]
        if len(out_subset) > 0 and len(pad_subset) > 0:
            out_ret = 1 - out_subset["is_churned"].mean()
            pad_ret = 1 - pad_subset["is_churned"].mean()
            gap_pp  = (out_ret - pad_ret) * 100
            rel_gap = (out_ret / pad_ret - 1) * 100 if pad_ret > 0 else 0
            st.info(
                f"📈 **Budget signal**: outbound_sales retains at **{out_ret:.1%}** vs "
                f"paid_search at **{pad_ret:.1%}** — a **{gap_pp:+.1f} pp** "
                f"({rel_gap:+.1f}% relative) advantage. Consider reallocating 15–25% of "
                f"paid_search spend toward outbound motion, contingent on comparable CAC."
            )


# ------------------------------------------------------------------------------
# Page 3 — Head of CS
# ------------------------------------------------------------------------------

def page_cs(filters: dict) -> None:
    st.title("Head of Customer Success")
    st.caption("At-risk accounts, health distribution, cohort tracking.")

    accounts = filter_accounts(q_accounts(), filters)
    active   = accounts[~accounts["is_churned"]].copy()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Active accounts", f"{len(active):,}")
    if len(active) > 0:
        at_risk = active[active["health_score"] < 40]
        c2.metric("At-risk (score < 40)", f"{len(at_risk):,}",
                  f"{len(at_risk)/len(active):.1%} of book")
        c3.metric("Avg health score", f"{active['health_score'].mean():.0f}")
        no_recent = active[(active["days_since_last_event"].isna()) |
                            (active["days_since_last_event"] > 30)]
        c4.metric("No activity 30+ days", f"{len(no_recent):,}",
                  f"{len(no_recent)/len(active):.1%} of book")
    else:
        c2.metric("At-risk", "—")
        c3.metric("Avg health score", "—")
        c4.metric("No activity 30+ days", "—")

    st.markdown("---")

    # Health distribution
    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Health score distribution (active accounts)")
        if len(active) > 0:
            fig = px.histogram(active, x="health_score", nbins=25,
                               color_discrete_sequence=["#1976D2"])
            fig.add_vline(x=40, line_dash="dash", line_color="red",
                          annotation_text="At-risk threshold")
            fig.update_layout(height=350, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No active accounts match the current filters.")

    with col_b:
        st.subheader("Health by tier")
        if len(active) > 0:
            fig = px.box(active, x="tier", y="health_score", color="tier",
                         color_discrete_map=TIER_COLORS,
                         category_orders={"tier": ["Starter", "Growth", "Business", "Enterprise"]})
            fig.update_layout(height=350, showlegend=False,
                              margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No active accounts match the current filters.")

    # At-risk accounts table
    st.subheader("Top 25 at-risk accounts (sorted by lowest health score)")
    if len(active) > 0:
        risk_table = (active.nsmallest(25, "health_score")
                            [["account_id", "company_name", "tier", "acquisition_channel",
                              "current_mrr", "health_score", "days_since_last_event",
                              "active_users_28d", "events_28d"]]
                            .reset_index(drop=True))
        risk_table["current_mrr"] = risk_table["current_mrr"].apply(lambda x: f"${x:,.0f}")
        st.dataframe(risk_table, use_container_width=True, hide_index=True)
    else:
        st.info("No active accounts to display.")


# ------------------------------------------------------------------------------
# Page 4 — Head of Product
# ------------------------------------------------------------------------------

def page_product(filters: dict) -> None:
    st.title("Head of Product")
    st.caption("Engagement, 'aha moment' analysis, and feature adoption signals.")

    accounts = filter_accounts(q_accounts(), filters)

    # Aha moment: early integration
    st.subheader("Aha moment: connecting an integration in the first 14 days")

    pivot = (accounts.groupby(["tier", "early_integration_flag"])
                      .agg(n=("account_id", "count"),
                           churn_rate=("is_churned", "mean"))
                      .reset_index())

    fig = px.bar(pivot, x="tier", y="churn_rate", color="early_integration_flag",
                 barmode="group",
                 category_orders={"tier": ["Starter", "Growth", "Business", "Enterprise"]},
                 color_discrete_map={True: "#2E7D32", False: "#C62828"},
                 labels={"churn_rate": "Logo churn rate",
                         "early_integration_flag": "Early integration"})
    fig.update_layout(height=400, yaxis_tickformat=".0%",
                      margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig, use_container_width=True)

    early_churn  = accounts.loc[accounts["early_integration_flag"], "is_churned"].mean()
    late_churn   = accounts.loc[~accounts["early_integration_flag"], "is_churned"].mean()
    if late_churn > 0:
        rel_lift = (1 - early_churn / late_churn) * 100
        st.success(
            f"🎯 Accounts that connect an integration within 14 days churn at **{early_churn:.1%}** "
            f"vs **{late_churn:.1%}** for everyone else — a **{rel_lift:.0f}%** relative reduction "
            f"in churn. This is the strongest leading indicator we have."
        )

    st.markdown("---")

    # Engagement by tier
    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Activity (last 28 days) by tier")
        active = accounts[~accounts["is_churned"]].copy()
        if len(active) > 0:
            fig = px.box(active, x="tier", y="events_28d", color="tier",
                         color_discrete_map=TIER_COLORS,
                         category_orders={"tier": ["Starter", "Growth", "Business", "Enterprise"]})
            fig.update_yaxes(type="log")
            fig.update_layout(height=350, showlegend=False,
                              margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No active accounts in filter.")

    with col_b:
        st.subheader("Integration usage (28d) vs health")
        active = accounts[~accounts["is_churned"]].copy()
        if len(active) > 0:
            fig = px.scatter(active.sample(min(1000, len(active)), random_state=42),
                             x="integration_actions_28d", y="health_score",
                             color="tier", color_discrete_map=TIER_COLORS,
                             opacity=0.55,
                             labels={"integration_actions_28d": "Integration actions (28d)"})
            fig.update_layout(height=350, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No active accounts in filter.")


# ------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------

def main() -> None:
    filters = render_sidebar()

    pages = {
        "CEO Dashboard":   page_ceo,
        "Head of Growth":  page_growth,
        "Head of CS":      page_cs,
        "Head of Product": page_product,
    }
    pages[filters["page"]](filters)

    st.markdown("---")
    st.caption(
        "Synthetic data — 24-month window 2024-05-01 → 2026-05-01. "
        "Built from dbt marts (`dim_account_lifecycle`, `fct_account_cohorts`, "
        "`fct_retention_curves`)."
    )


if __name__ == "__main__":
    main()
