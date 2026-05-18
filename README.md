# B2B SaaS Retention & Expansion Analytics

**Cohort-based engagement and churn diagnostics for a synthetic 24-month B2B SaaS dataset.**

![python](https://img.shields.io/badge/python-3.10%2B-blue)
![dbt](https://img.shields.io/badge/dbt--duckdb-1.10-orange)
![duckdb](https://img.shields.io/badge/duckdb-1.0-yellow)
![streamlit](https://img.shields.io/badge/streamlit-1.36-red)
![tests](https://img.shields.io/badge/dbt%20tests-107%20passing-brightgreen)

End-to-end analytics engineering project that simulates 24 months of B2B SaaS
activity (4,000 accounts, 12,952 users, 5.5M events), loads it into DuckDB,
transforms it through a dbt project with 107 data tests, runs six portfolio-grade
analyses (cohort retention, KM survival, NRR waterfall, churn modeling with SHAP),
and exposes the results through a four-persona Streamlit dashboard.

---

## Architecture

```mermaid
flowchart LR
    A[generate_saas_data.py<br/>Numpy · Pandas · Faker · SciPy] -->|5 CSVs| B[data/raw/]
    B -->|load_to_duckdb.py| C[(saas_retention.db<br/>DuckDB)]
    C -->|raw.* tables| D[dbt project<br/>staging → intermediate → marts<br/>107 data tests]
    D -->|main_marts.*| E[run_analyses.py<br/>Lifelines · scikit-learn · SHAP]
    D -->|main_marts.*| F[app.py<br/>Streamlit dashboard<br/>4 persona views]
    E --> G[plots/*.png]
    F --> H[http://localhost:8501]

    classDef code fill:#1976D2,color:#fff,stroke:#0D47A1
    classDef data fill:#FFA000,color:#000,stroke:#FF6F00
    classDef out fill:#2E7D32,color:#fff,stroke:#1B5E20

    class A,D,E,F code
    class B,C data
    class G,H out
```

**Data model:**
* `raw.*` — landing tables from CSVs (Phase 2)
* `main_staging.*` — cleaned views with light derivations (Phase 3, materialized as views)
* `main_marts.dim_account_lifecycle` — wide account dimension (4,000 rows)
* `main_marts.fct_account_cohorts` — cohort summary (471 rows)
* `main_marts.fct_retention_curves` — cohort retention triangle (6,324 rows)

---

## Data dictionary (brief)

### Raw → Staging layer

| Table | Grain | Key columns |
|---|---|---|
| `dim_accounts` | 1 row per account | `account_id` PK, `tier`, `acquisition_channel`, `signup_date`, `seats_contracted`, `starting_mrr`, `integration_connected_date`, `early_integration_flag`, `churn_date`, `is_churned` |
| `dim_users` | 1 row per user | `user_id` PK, `account_id` FK, `role`, `created_date`, `deactivated_date` |
| `fact_events` | 1 row per event (5.5M) | `event_id` PK, `user_id`, `account_id`, `event_timestamp`, `event_type` (8 types: `login`, `dashboard_view`, `report_run`, `data_export`, `integration_action`, `comment_post`, `api_call`, `workspace_create`) |
| `fact_subscriptions` | 1 row per (account, billing period) | `subscription_event_id` PK, `account_id`, `period_start`, `period_end`, `seats`, `mrr`, `status` ∈ {new, active, expanded, contracted, churned} |
| `fact_expansion` | 1 row per MRR change | `expansion_event_id` PK, `account_id`, `event_date`, `prev_mrr`, `mrr`, `mrr_delta`, `change_type` ∈ {expansion, contraction, churn} |

### Marts layer (the analyst-facing tables)

| Table | Grain | Notable columns |
|---|---|---|
| `dim_account_lifecycle` | 1 row per account | Everything from `stg_accounts` + current MRR (from latest non-churn sub), engagement signals (`events_lifetime`, `events_28d`, `active_users_28d`, `days_since_last_event`), and a transparent **`health_score`** ∈ [0, 100] |
| `fct_account_cohorts` | (signup_month, tier, channel) | `cohort_size`, `logo_churn_rate`, `net_revenue_retention`, `avg_health_score`, `pct_early_integration` |
| `fct_retention_curves` | (cohort_month, tier, channel, months_since_signup) | `cohort_size_at_age`, `surviving_accounts`, `retention_rate` — emitted only for cells where the full N-month window is observable |

Full column documentation lives in `dbt/models/*/_models.yml` and is browseable via `dbt docs serve`.

---

## How to run (start to finish — copy-paste sequential)

This walkthrough is for a fresh machine. Adapt only the venv activation line for your OS. Total time end-to-end is **~5 minutes** on a modern laptop.

### Prerequisites

* Python **3.10+** (3.11 recommended)
* Git
* ~500 MB free disk space (the generated `fact_events.csv` is ~400 MB)

### Step 0 — Clone and set up the environment

```bash
git clone <your-repo-url> saas-retention-analytics
cd saas-retention-analytics

# Create + activate a virtual environment
# --- macOS / Linux ---
python3 -m venv .venv
source .venv/bin/activate
# --- Windows PowerShell ---
# python -m venv .venv
# .venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install -r requirements.txt
```

### Step 1 — Generate the synthetic data (~1 min)

```bash
python generate_saas_data.py
```

Writes five CSVs into `data/raw/`:
```
dim_accounts.csv         ~440 KB    4,000 rows
dim_users.csv            ~890 KB   12,952 rows
fact_events.csv          ~400 MB  5,505,695 rows   ← the big one
fact_subscriptions.csv   ~2.4 MB   34,751 rows
fact_expansion.csv       ~370 KB    4,649 rows
```

Want a smaller dataset for iteration? Flags:
```bash
python generate_saas_data.py --event-rate-scale 0.3    # ~120 MB events
python generate_saas_data.py --gzip                    # ~100 MB events
python generate_saas_data.py --n-accounts 1000         # smaller everything
```

### Step 2 — Load CSVs into DuckDB (~10 s)

```bash
python load_to_duckdb.py
```

Creates `saas_retention.db` (~290 MB) in the project root. Prints 33 validation checks (PK uniqueness, referential integrity, date ranges, internal consistency).

Expected output ends with:
```
✓ All validation checks passed.
✓ Database written to: <project_root>/saas_retention.db
Total rows loaded:    5,562,047
```

### Step 3 — Build the dbt project (~10 s)

```bash
cd dbt
dbt deps --profiles-dir .              # install dbt_utils
dbt build --profiles-dir .             # run + test in one command
dbt docs generate --profiles-dir .     # generate the docs site
cd ..
```

Expected output ends with:
```
Done. PASS=115 WARN=0 ERROR=0 SKIP=0 NO-OP=0 TOTAL=115
```

(115 = 8 models + 107 data tests.)

**Optional:** browse the docs site:
```bash
cd dbt
dbt docs serve --profiles-dir .        # opens http://localhost:8080
cd ..
```

**Why `--profiles-dir .`?** This project ships `profiles.yml` inside `dbt/` so it's self-contained. Without the flag, dbt looks in `~/.dbt/profiles.yml`. If you'd rather set it once per session: `export DBT_PROFILES_DIR=$(pwd)/dbt`.

### Step 4 — Run the six analyses (~30–45 s)

```bash
python run_analyses.py
```

Writes 7 PNGs into `plots/` and prints key insights for each analysis. Run a single one with `--analysis N` (1–6).

### Step 5 — Launch the Streamlit dashboard

```bash
streamlit run app.py
```

Opens at **http://localhost:8501**. Switch between the four persona views via the sidebar.

To stop the server: `Ctrl+C` in the terminal.

### Google Colab quick path

If you'd rather run this in Colab:

```python
# Cell 1 — install everything Colab doesn't already have
!pip install faker==25.2.0 duckdb==1.0.0 dbt-duckdb==1.10.1 \
             lifelines==0.28.0 shap==0.45.1 streamlit==1.36.0 plotly==5.22.0

# Cell 2 — generate data
!python generate_saas_data.py

# Cell 3 — load to DuckDB
!python load_to_duckdb.py

# Cell 4 — dbt build (assumes dbt/ folder is uploaded next to the scripts)
!cd dbt && dbt deps --profiles-dir . && dbt build --profiles-dir .

# Cell 5 — analyses
!python run_analyses.py

# Cell 6 — Streamlit via ngrok tunnel (free ngrok account required)
!pip install pyngrok --quiet
!nohup streamlit run app.py --server.port 8501 &
from pyngrok import ngrok
print(ngrok.connect(8501))
```

---

## Key findings

(Numbers below come from the default `--seed 42` dataset and are reproducible.)

### 1. Outbound sales retains accounts ~7% better than paid search
* Overall retention: outbound_sales **58.6%** vs paid_search **54.8%** (+3.8 pp)
* Pairwise Kaplan-Meier log-rank: χ² = 6.7, p = 0.0097 (significant)
* **Implication**: reallocating 15-25% of paid_search budget toward outbound is defensible on retention alone, before accounting for ACV differences (outbound also tends to land larger accounts).

![Retention curves by channel](plots/02_retention_by_channel.png)

### 2. Connecting an integration in the first 14 days is the strongest leading indicator we have
Tier-controlled effects (so it isn't just an Enterprise-mix artifact):

| Tier | Churn (no early integration) | Churn (early integration) | Relative reduction |
|---|---:|---:|---:|
| Starter | 60.3% | 49.6% | −18% |
| Growth | 43.1% | 38.4% | −11% |
| Business | 30.0% | 23.1% | −23% |
| Enterprise | 20.6% | 12.8% | **−38%** |

**Implication**: aggressively driving integration setup in the onboarding sequence is the highest-leverage product investment.

![Early integration lift](plots/04_early_integration_lift.png)

### 3. Logo churn ≠ revenue churn for Enterprise
Enterprise has the **lowest logo churn (16.7%)** but the **highest within-account seat churn (~20% vs ~9% for other tiers)**. Net revenue retention requires watching both — losing seats inside a retained account dilutes NRR almost as much as losing the account.

![Kaplan-Meier survival](plots/03_kaplan_meier_survival.png)

### 4. Q4 cohorts retain ~3 pp worse than non-Q4
At ages 0–6 months: Q4 cohorts averaged **86.1%** retention vs **88.8%** for non-Q4 cohorts. Likely driven by Q4 budget-cycle rushed buying decisions.

![Cohort retention heatmap](plots/01_cohort_retention_heatmap.png)

### 5. The signup-time churn model is honest, not magical
A logistic regression using only signup-time features (tier, channel, seats, MRR, early_integration, Q4) gets **Test AUC = 0.665** — modest, which is what we'd expect. Tier is the dominant predictor, early_integration_flag the second-strongest. The lesson: production churn models need post-signup engagement signals lagged by the prediction horizon to do better, and any model claiming AUC > 0.9 from this kind of feature set probably has temporal leakage.

![SHAP feature importance](plots/06_churn_model_shap.png)

---

## Repository layout

```
saas-retention-analytics/
├── README.md                       ← this file
├── data_generation.md              ← deep-dive on the data generator
├── BLOG_POST.md                    ← writeup for portfolio
├── LOOM_SCRIPT.md                  ← video walkthrough script
├── requirements.txt
│
├── generate_saas_data.py           ← Phase 1
├── load_to_duckdb.py               ← Phase 2
├── run_analyses.py                 ← Phase 4
├── app.py                          ← Phase 5 (Streamlit)
│
├── data/
│   └── raw/                        ← CSVs from Phase 1
├── plots/                          ← PNGs from Phase 4
├── saas_retention.db               ← DuckDB file (Phase 2)
│
└── dbt/                            ← Phase 3
    ├── README.md
    ├── dbt_project.yml
    ├── profiles.yml
    ├── packages.yml
    ├── models/
    │   ├── staging/                ← 5 stg_* models + sources.yml + tests
    │   ├── intermediate/           ← 2 ephemeral int_* models
    │   └── marts/                  ← 3 mart tables + tests
    └── tests/                      ← 2 singular tests
```

---

## What I'd do with more time

* **Cox proportional hazards model** (lifelines.CoxPHFitter) on top of the KM analysis to get covariate effect sizes and hazard ratios with confidence intervals — much richer than the log-rank dichotomy.
* **Time-varying churn model** with engagement features computed at `signup + 30d`, predicting churn between months 1 and 6. Removes the temporal leakage of the current signup-time-only model without falling into the "engagement-leaks-the-outcome" trap.
* **dbt snapshots** on `dim_accounts` to track tier upgrades / downgrades and acquisition_channel reattribution over time.
* **Cohort-LTV** modeling combining survival curves with average MRR per surviving account; especially useful for CAC payback analyses.
* **A/B-test scaffolding**: a small framework to define experiments (treatment = early-integration prompt at day 7), bucket accounts, and compute lift with proper variance estimators.
* **Anomaly detection** on the engagement time series — current health_score is a snapshot; a rolling deviation metric would catch accounts whose engagement just collapsed last week.
* **CI**: GitHub Actions that runs `python generate_saas_data.py --n-accounts 200` + `load_to_duckdb.py` + `dbt build` + `run_analyses.py` on every push, so the whole pipeline is continuously verified.
* **Tighter dbt tests**: I've got 107 but several are basic. A few specific data-quality tests I'd add: monotonic cumulative MRR per cohort, no contraction events from zero MRR, all `integration_connected_date >= signup_date`.

---

## License & data

All data is **fully synthetic**, generated deterministically from `--seed 42`. No real company information appears anywhere in this repository.
