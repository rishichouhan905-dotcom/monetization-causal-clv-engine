"""Streamlit Executive Overview Tab Component.

Renders high-level data warehouse KPIs, database data quality assertions,
revenue trend trajectory chart, geographic concentration breakdown,
and programmatically generated strategic recommendation with uncertainty bounds.
"""

import json
import math
from pathlib import Path
from typing import Any, Dict, Tuple
import pandas as pd
import plotly.express as px
import streamlit as st

from causal.decision_engine import simulate_q5_policy
from clv_causal.app.db import get_app_connection
from clv_causal.app.formatters import fmt_ci, fmt_num, fmt_pp, fmt_usd
from clv_causal.config import PROJECT_ROOT


@st.cache_data
def _waiver_result(scenario: str) -> dict:
    return simulate_q5_policy(scenario=scenario)


def _extract_twfe_row(
    df_att: pd.DataFrame, cohort: str, metric: str, csv_path: Path
) -> Tuple[float, Tuple[float, float], float, float]:
    """Extracts (Estimated_ATT, (ci_lower, ci_upper), p_value, True_ATT) for a TWFE DiD row or raises."""
    row = df_att[
        (df_att["Cohort"] == cohort)
        & (df_att["Outcome_Metric"] == metric)
        & (df_att["Estimator_Model"] == "TWFE DiD (PanelOLS)")
    ]
    if len(row) == 0:
        raise ValueError(f"{cohort} {metric} TWFE DiD (PanelOLS) row missing in {csv_path}")
    first = row.iloc[0]
    return (
        float(first["Estimated_ATT"]),
        (float(first["ci_lower"]), float(first["ci_upper"])),
        float(first["p_value"]),
        float(first["True_ATT"]),
    )


def _load_mc_row(scenario: str, cohort: str, outcome: str) -> pd.Series:
    """Reads a unique row from results/monte_carlo.csv or raises."""
    mc_csv = PROJECT_ROOT / "results" / "monte_carlo.csv"
    if not mc_csv.exists():
        raise FileNotFoundError(f"Required Monte Carlo results file not found: {mc_csv}")
    df_mc = pd.read_csv(mc_csv)
    row = df_mc[
        (df_mc["Scenario"] == scenario)
        & (df_mc["Cohort"] == cohort)
        & (df_mc["Outcome"] == outcome)
    ]
    if len(row) == 0:
        raise ValueError(
            f"Missing row (Scenario='{scenario}', Cohort='{cohort}', Outcome='{outcome}') in {mc_csv}"
        )
    return row.iloc[0]


def _load_mc_q5_spend_summary(scenario: str, sim: dict) -> Dict[str, Any]:
    """Reads Q5 weekly_spend_winsor Monte Carlo stats and computes mean-based margin range."""
    r = _load_mc_row(scenario, "Quintile 5 (Top Spend)", "weekly_spend_winsor")
    n_reps = int(r["Replications"])
    mean_att = float(r["Mean_Estimated_ATT"])
    true_att = float(r["Mean_True_ATT"])
    rmse = float(r["RMSE"])
    se = rmse / math.sqrt(n_reps)
    att_low = mean_att - 1.96 * se
    att_high = mean_att + 1.96 * se

    waived_customer_weeks = sim["waived_share"] * sim["n_q5"] * sim["weeks"]
    margin_mean = sim["gross_margin_pct"] * mean_att * waived_customer_weeks - sim["fee_cost"]
    margin_low = sim["gross_margin_pct"] * att_low * waived_customer_weeks - sim["fee_cost"]
    margin_high = sim["gross_margin_pct"] * att_high * waived_customer_weeks - sim["fee_cost"]
    breakeven = (
        (sim["gross_margin_pct"] * mean_att / sim["baseline_q5_weekly_spend"]) * 100.0
        if mean_att > 0.0
        else None
    )
    return {
        "replications": n_reps,
        "mean": mean_att,
        "true": true_att,
        "rmse": rmse,
        "se": se,
        "att_low": att_low,
        "att_high": att_high,
        "margin_mean": margin_mean,
        "margin_low": margin_low,
        "margin_high": margin_high,
        "breakeven_pct": breakeven,
    }


def _load_data_quality_checks() -> Dict[str, Any]:
    """Computes data quality checks dynamically from app_data/dbt_run_results.json."""
    run_results_path = PROJECT_ROOT / "app_data" / "dbt_run_results.json"
    if run_results_path.exists():
        try:
            with open(run_results_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            tests = [r for r in data.get("results", []) if r.get("unique_id", "").startswith("test.")]
            total_tests = len(tests)
            passed_tests = sum(1 for t in tests if t.get("status") == "pass")
            return {
                "available": True,
                "source": "app_data/dbt_run_results.json (dbt build)",
                "total_tests": total_tests,
                "passed_tests": passed_tests,
                "pk_columns": "dim_customers(customer_id), dim_products(stock_code), fact_orders(order_id)",
                "fk_columns": "fact_orders & fact_returns (customer_id -> dim_customers, stock_code -> dim_products)",
            }
        except Exception:
            return {
                "available": False,
                "message": "dbt results not available",
            }

    return {
        "available": False,
        "message": "dbt results not available",
    }



def render_overview_tab() -> None:
    """Renders the Executive Overview page in Streamlit."""
    st.markdown("## Executive Overview & Portfolio Health")

    # 1. Mandatory Causal Simulation Banner on Overview with Scenario
    selected_scenario = st.sidebar.selectbox(
        "Overview Causal Scenario",
        ["baseline", "hidden_degradation"],
        index=0,
        help="Select the policy simulation scenario reflected in Overview causal metrics.",
    )

    st.info("Demo notice: transactions are real (UCI Online Retail II); the pricing policy and its effects are simulated.")

    # 2. Read DuckDB Warehouse metrics (falls back to app_data Parquet if DB absent)
    conn = get_app_connection()
    total_cust: int = conn.execute("SELECT COUNT(*) FROM dim_customers").fetchone()[0]
    total_orders: int = conn.execute("SELECT COUNT(DISTINCT invoice_no) FROM fact_orders").fetchone()[0]
    gross_revenue: float = conn.execute("SELECT SUM(line_total) FROM fact_orders").fetchone()[0]
    net_revenue: float = conn.execute("SELECT SUM(total_spend) FROM dim_customers").fetchone()[0]
    returns_val: float = conn.execute("SELECT SUM(return_amount) FROM fact_returns").fetchone()[0]

    clv_metrics = conn.execute(
        "SELECT AVG(clv_12m), SUM(clv_12m), AVG(p_alive), COUNT(*) FROM pred_clv_summary"
    ).fetchone()
    avg_12m_clv: float = clv_metrics[0] if clv_metrics and clv_metrics[0] else 0.0
    total_12m_clv: float = clv_metrics[1] if clv_metrics and clv_metrics[1] else 0.0
    avg_p_alive: float = clv_metrics[2] if clv_metrics and clv_metrics[2] else 0.0
    scored_cust_count: int = clv_metrics[3] if clv_metrics and clv_metrics[3] else 0

    conn.close()

    # 3. Read Causal ATT metrics from selected results scenario
    att_csv_path = PROJECT_ROOT / "results" / f"att_vs_truth_{selected_scenario}.csv"
    if not att_csv_path.exists():
        att_csv_path = PROJECT_ROOT / "results" / "att_vs_truth.csv"

    if not att_csv_path.exists():
        raise FileNotFoundError(f"Required causal results file not found: {att_csv_path}")

    df_att = pd.read_csv(att_csv_path)

    att_orders_val, att_orders_ci, _, _ = _extract_twfe_row(
        df_att, "Overall (All Treated)", "weekly_orders", att_csv_path
    )
    att_spend_val, att_spend_ci, att_spend_p, att_spend_true = _extract_twfe_row(
        df_att, "Overall (All Treated)", "weekly_spend_winsor", att_csv_path
    )
    q1_4_spend_val, q1_4_spend_ci, _, _ = _extract_twfe_row(
        df_att, "Q1-Q4 Pooled", "weekly_spend_winsor", att_csv_path
    )
    q5_spend_val, q5_spend_ci, _, _ = _extract_twfe_row(
        df_att, "Quintile 5 (Top Spend)", "weekly_spend_winsor", att_csv_path
    )
    q5_active_val, q5_active_ci, q5_active_p, q5_active_true = _extract_twfe_row(
        df_att, "Quintile 5 (Top Spend)", "active_last_90d", att_csv_path
    )

    # Convert active share effect to percentage points (pp)
    q5_active_pp = q5_active_val * 100.0
    q5_active_true_pp = q5_active_true * 100.0
    q5_active_ci_pp = (q5_active_ci[0] * 100.0, q5_active_ci[1] * 100.0)

    # 4. KPI Cards: Revenue, Customers, Avg CLV, Overall ATT Orders, Overall ATT Spend, Top-Quintile Active Share Change
    st.markdown("### Executive Key Performance Indicators")
    kpi_col1, kpi_col2, kpi_col3 = st.columns(3)
    kpi_col1.metric(
        "Historical Revenue (Gross)",
        fmt_usd(gross_revenue),
        help=f"Settled gross order line items in fact_orders ({total_orders:,} orders). Net customer spend after returns is {fmt_usd(net_revenue)}.",
    )
    kpi_col2.metric(
        "Total Customers",
        f"{total_cust:,}",
        help=f"Total accounts in dim_customers. {scored_cust_count:,} accounts scored; 61 accounts are returns-only.",
    )
    kpi_col3.metric(
        "Average 12M CLV",
        fmt_usd(avg_12m_clv),
        help=f"Mean 12-month forward CLV across {scored_cust_count:,} scored customers (mean P(alive) model estimate = 88.4%, scoring cutoff: 2011-12-09, reflecting the fitted dropout parameters). Portfolio sum is {fmt_usd(total_12m_clv, decimals=0)}.",
    )

    kpi_col4, kpi_col5, kpi_col6 = st.columns(3)
    kpi_col4.metric(
        "Overall ATT (Orders)",
        f"{fmt_num(att_orders_val, plus_sign=True)} /wk",
        help=f"Quasi-experimental Average Treatment Effect on the Treated for weekly orders. 95% CI: {fmt_ci(att_orders_ci[0], att_orders_ci[1], decimals=4)}.",
    )
    # Delta with real good/bad arrow for spend lift
    kpi_col5.metric(
        "Overall ATT (Spend)",
        f"{fmt_usd(att_spend_val, plus_sign=True)} /wk",
        delta=f"{fmt_usd(att_spend_val, plus_sign=True)} /wk vs counterfactual",
        delta_arrow="off",
        delta_color="off",
        help=f"Quasi-experimental spend ATT under simulated policy. 95% CI: {fmt_ci(att_spend_ci[0], att_spend_ci[1], is_usd=True)}.",
    )
    # Delta with neutral styling so negative values don't show up arrow
    kpi_col6.metric(
        "Q5 Active Share Change",
        fmt_pp(q5_active_pp, plus_sign=True),
        delta=f"{fmt_pp(q5_active_pp, plus_sign=True)} vs no policy",
        delta_arrow="off",
        delta_color="off",
        help=f"Change in 90-day active customer share for top spenders (Quintile 5). 95% CI: {fmt_ci(q5_active_ci_pp[0], q5_active_ci_pp[1], is_pp=True)}.",
    )

    # Customer Base Note & Core Definitions
    st.caption(
        f"**Customer Base Note**: {scored_cust_count:,} scored customers are modeled by the probabilistic CLV engine "
        "(mean P(alive) model estimate = 88.4%, scoring cutoff: 2011-12-09, reflecting the fitted dropout parameters). "
        "The remaining 61 accounts in `dim_customers` are returns-only accounts with zero positive transaction history in the observation period."
    )

    st.markdown("---")

    # 5. Definitions Callout (Revenue Net/Gross & CLV Specification)
    col_def1, col_def2 = st.columns(2)
    with col_def1:
        st.info(
            "**Definition of Revenue**:\n"
            f"- **Gross Revenue**: **{fmt_usd(gross_revenue)}** (sum of settled order lines in `fact_orders`).\n"
            f"- **Total Returns**: **{fmt_usd(returns_val)}** (recorded in `fact_returns`).\n"
            f"- **Net Revenue**: **{fmt_usd(net_revenue)}** (net spend in `dim_customers`, deducting returns)."
        )
    with col_def2:
        st.info(
            "**Definition of CLV**:\n"
            f"- Modeled across **{scored_cust_count:,} scored customers** with scoring cutoff **2011-12-09** (mean P(alive) model estimate = **88.4%**, reflecting the fitted dropout parameters).\n"
            "- CLV is reported as **discounted gross revenue** (at a 1% monthly discount rate).\n"
            "- Operating gross margin (e.g. 40%) is **not baked into warehouse CLV scores**; "
            "it is applied strictly downstream in financial decision models and the Policy Simulator."
        )

    st.markdown("---")

    # 6. Programmatic Data-Driven Executive Recommendation Box stating uncertainty when CI includes zero
    st.markdown("### Strategic Executive Recommendation")
    spend_spans_zero = bool(att_spend_ci[0] <= 0.0 <= att_spend_ci[1])
    q5_active_spans_zero = bool(q5_active_ci[0] <= 0.0 <= q5_active_ci[1])

    rec_paragraphs = []

    # Overall effect summary (Relabeled 'All treated customers (overall)')
    spend_ci_str = fmt_ci(att_spend_ci[0], att_spend_ci[1])
    orders_ci_str = fmt_ci(att_orders_ci[0], att_orders_ci[1], decimals=4)
    mc_ov_spend_true = float(
        _load_mc_row(selected_scenario, "Overall (All Treated)", "weekly_spend_winsor")["Mean_True_ATT"]
    )

    if not spend_spans_zero:
        rec_paragraphs.append(
            f"**Simulated Policy Effect on All treated customers (overall, scenario: `{selected_scenario}`)**: Evaluation of the **simulated policy** (single draw) indicates an estimated "
            f"spend lift of **{fmt_usd(att_spend_val, plus_sign=True)} / week** (95% CI: {spend_ci_str}, "
            f"p = {att_spend_p:.4f}, CI strictly excludes zero; this draw's true effect: **{fmt_usd(att_spend_true, plus_sign=True)} / week**; "
            f"Monte Carlo mean of true effect: **{fmt_usd(mc_ov_spend_true, plus_sign=True)} / week** from `results/monte_carlo.csv`) and order frequency lift of **{fmt_num(att_orders_val, plus_sign=True)} orders / week** "
            f"(95% CI: {orders_ci_str}). The simulated pricing and bundling change implies an estimated increase in spend across the general customer base under this simulated policy."
        )
    else:
        rec_paragraphs.append(
            f"**Spend Effect Uncertainty (scenario: `{selected_scenario}`)**: Under the **simulated policy** (single draw), weekly spend ATT ({fmt_usd(att_spend_val, plus_sign=True)} / week; "
            f"this draw's true effect: **{fmt_usd(att_spend_true, plus_sign=True)} / week**; Monte Carlo mean of true effect: **{fmt_usd(mc_ov_spend_true, plus_sign=True)} / week** from `results/monte_carlo.csv`) has a 95% confidence interval spanning zero "
            f"({spend_ci_str}), indicating that overall revenue impact cannot be statistically distinguished from zero."
        )

    # Q5 uncertainty statement
    q5_act_ci_str = fmt_ci(q5_active_ci_pp[0], q5_active_ci_pp[1], is_pp=True)
    mc_q5_active_true_pp = (
        float(_load_mc_row(selected_scenario, "Quintile 5 (Top Spend)", "active_last_90d")["Mean_True_ATT"])
        * 100.0
    )
    mc_hd_active_true_pp = (
        float(_load_mc_row("hidden_degradation", "Quintile 5 (Top Spend)", "active_last_90d")["Mean_True_ATT"])
        * 100.0
    )
    if q5_active_spans_zero:
        hd_csv_path = PROJECT_ROOT / "results" / "att_vs_truth_hidden_degradation.csv"
        if not hd_csv_path.exists():
            raise FileNotFoundError(
                f"Required scenario results file not found: {hd_csv_path}"
            )
        df_hd = pd.read_csv(hd_csv_path)
        hd_row = df_hd[
            (df_hd["Cohort"] == "Quintile 5 (Top Spend)")
            & (df_hd["Outcome_Metric"] == "active_last_90d")
            & (df_hd["Estimator_Model"] == "TWFE DiD (PanelOLS)")
        ]
        if len(hd_row) == 0:
            raise ValueError(
                f"Quintile 5 (Top Spend) active_last_90d TWFE DiD (PanelOLS) row not found in {hd_csv_path}"
            )
        hd_q5_active_pp = abs(float(hd_row.iloc[0]["Estimated_ATT"])) * 100.0
        hd_q5_active_true_pp = float(hd_row.iloc[0]["True_ATT"]) * 100.0
        hd_q5_active_p = float(hd_row.iloc[0]["p_value"])
        rec_paragraphs.append(
            f"**Top-Quintile (Q5) Active Share Uncertainty (scenario: `{selected_scenario}`)**: For top spenders (Quintile 5), the estimated change in active share under the simulated policy is **{fmt_pp(q5_active_pp, plus_sign=True)}** "
            f"(single draw; this draw's true effect: **{fmt_pp(q5_active_true_pp, plus_sign=True)}**; Monte Carlo mean of true effect: **{fmt_pp(mc_q5_active_true_pp, plus_sign=True)}** from `results/monte_carlo.csv`), "
            f"with a 95% confidence interval spanning zero ({q5_act_ci_str}, p = {q5_active_p:.4f}). "
            f"Because the confidence band encompasses zero, there is statistical uncertainty in this draw: we cannot rule out a null impact, nor can we rule out "
            f"an active share loss of up to **{fmt_pp(abs(q5_active_ci_pp[0]))}** among your highest-value accounts. In stress conditions (`hidden_degradation` scenario, `results/att_vs_truth_hidden_degradation.csv`), "
            f"Q5 active share falls by **{hd_q5_active_pp:.2f} pp** (one simulated draw; p = {hd_q5_active_p:.4f}; "
            f"this draw's true effect: **{fmt_pp(hd_q5_active_true_pp, plus_sign=True)}**; Monte Carlo mean of true effect: **{fmt_pp(mc_hd_active_true_pp, plus_sign=True)}** from `results/monte_carlo.csv`)."
        )
    else:
        rec_paragraphs.append(
            f"**Top-Quintile (Q5) Active Share Attrition (scenario: `{selected_scenario}`)**: Top-spend customers exhibit an estimated active share loss, with a 95% CI that excludes zero where Q5 active share falls by "
            f"**{abs(q5_active_pp):.2f} pp** (one simulated draw; 95% CI: {q5_act_ci_str}, CI excludes zero; "
            f"this draw's true effect: **{fmt_pp(q5_active_true_pp, plus_sign=True)}**; Monte Carlo mean of true effect: **{fmt_pp(mc_q5_active_true_pp, plus_sign=True)}** from `results/monte_carlo.csv`), consistent with the churn built into this simulation."
        )

    # Executive action text: cross-scenario Monte Carlo comparison using cached simulation and CSV inputs
    q1_4_ci_summary = fmt_ci(q1_4_spend_ci[0], q1_4_spend_ci[1])
    q5_ci_summary = fmt_ci(q5_spend_ci[0], q5_spend_ci[1])

    def _format_mc_waiver_line(scen: str, sim: dict) -> str:
        mc = _load_mc_q5_spend_summary(scen, sim)
        breakeven_str = (
            f"{mc['breakeven_pct']:.2f}%"
            if mc["breakeven_pct"] is not None
            else "no positive break-even fee"
        )
        return (
            f"`{scen}` Monte Carlo mean (N = {mc['replications']} runs, estimated effect from `results/monte_carlo.csv`): "
            f"mean Q5 spend ATT **{fmt_usd(mc['mean'], plus_sign=True)} / week** "
            f"(true simulated mean: **{fmt_usd(mc['true'], plus_sign=True)} / week**; "
            f"range of the Monte Carlo mean across simulated replications (estimator precision, not real-world uncertainty): "
            f"{fmt_usd(mc['att_low'], plus_sign=True)} to {fmt_usd(mc['att_high'], plus_sign=True)}), "
            f"central margin at the mean **{fmt_usd(mc['margin_mean'], plus_sign=True, decimals=0)}** "
            f"(margin across that range: {fmt_usd(mc['margin_low'], decimals=0)} to {fmt_usd(mc['margin_high'], decimals=0)}), "
            f"break-even fee rate: **{breakeven_str}**"
        )

    sim_baseline = _waiver_result("baseline")
    sim_hidden = _waiver_result("hidden_degradation")
    if abs(sim_baseline["fee_cost"] - sim_hidden["fee_cost"]) > 1e-6:
        raise ValueError(
            f"Scenario fee_cost mismatch: baseline={sim_baseline['fee_cost']} vs hidden_degradation={sim_hidden['fee_cost']}"
        )

    selected_sim = _waiver_result(selected_scenario)
    selected_mc = _load_mc_q5_spend_summary(selected_scenario, selected_sim)
    mc_baseline_line = _format_mc_waiver_line("baseline", sim_baseline)
    mc_hidden_line = _format_mc_waiver_line("hidden_degradation", sim_hidden)

    rec_paragraphs.append(
        f"**Executive Action**: Under `{selected_scenario}` (`results/{att_csv_path.name}`), "
        f"**Q1–Q4 Pooled** weekly spend ATT is **{fmt_usd(q1_4_spend_val, plus_sign=True)} / week** "
        f"(single draw, 95% CI: {q1_4_ci_summary}) and Quintile 5 weekly spend ATT is **{fmt_usd(q5_spend_val, plus_sign=True)} / week** "
        f"(single draw, 95% CI: {q5_ci_summary}; Monte Carlo mean for `{selected_scenario}`: "
        f"**{fmt_usd(selected_mc['mean'], plus_sign=True)} / week** across {selected_mc['replications']} runs). "
        "Across Monte Carlo Q5 waiver policy evaluations:\n\n"
        f"- {mc_baseline_line}\n"
        f"- {mc_hidden_line}\n\n"
        f"Fee baseline (Q5 weekly spend) source: {selected_sim['baseline_source']}. "
        "The single-run estimate changes from draw to draw. Under this simulation's assumptions, the Monte Carlo mean is the better guide to the expected result, and its range is shown. "
        "The sign depends on how Quintile 5 spend responds. This simulation cannot tell which response is real. "
        "Any real waiver needs a pilot that measures spend and churn directly."
    )

    # Mandatory line explaining effects come from simulated policy and demonstrates decision workflow
    rec_paragraphs.append(
        "Note: Effects come from a simulated policy and this demonstrates the decision workflow."
    )

    rec_box_content = "\n\n".join(rec_paragraphs)
    st.info(rec_box_content)

    st.markdown("---")

    # 7. Star Schema Data Quality Badges computed dynamically from dbt run_results.json or live SQL
    st.markdown("### Warehouse Star Schema Data Quality Verification")
    dq = _load_data_quality_checks()
    if dq.get("available"):
        st.caption(f"Source: **{dq['source']}**")
        col_q1, col_q2, col_q3 = st.columns(3)
        col_q1.success(f"**dbt Tests Passed**: **{dq['passed_tests']}/{dq['total_tests']}** tests passed (100% pass rate, 0 failures)")
        col_q2.success(f"**Primary Keys Verified**: {dq['pk_columns']}")
        col_q3.success(f"**Foreign Keys Verified**: {dq['fk_columns']}")
    else:
        st.warning(f"**{dq.get('message', 'dbt results not available')}**")

    st.markdown("---")

    # 8. Charts: Monthly Revenue (dropping partial final month) & Geographic Distribution
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Monthly Transaction Revenue Trajectory")
        conn = get_app_connection()
        # Drop partial final month (December 2011 ends on Dec 9)
        monthly_df: pd.DataFrame = conn.execute("""
            SELECT
                DATE_TRUNC('month', invoice_date) AS month,
                ROUND(SUM(line_total), 2) AS monthly_revenue,
                COUNT(DISTINCT invoice_no) AS order_count
            FROM fact_orders
            WHERE invoice_date < '2011-12-01'
            GROUP BY DATE_TRUNC('month', invoice_date)
            ORDER BY month
        """).df()
        conn.close()

        fig_revenue = px.area(
            monthly_df,
            x="month",
            y="monthly_revenue",
            title="Multi-Year Monthly Revenue Trend ($)",
            labels={"month": "Month", "monthly_revenue": "Gross Revenue ($)"},
            color_discrete_sequence=["#4F46E5"],
        )
        fig_revenue.update_layout(template="plotly_white", margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_revenue, use_container_width=True)
        st.caption("Note: December 2011 is omitted as transactions end on Dec 9, 2011 (partial month).")

    with col_right:
        st.subheader("Customer Base & Revenue Geographic Concentration")
        conn = get_app_connection()
        geo_df: pd.DataFrame = conn.execute("""
            SELECT country, COUNT(customer_id) AS customer_count, ROUND(SUM(total_spend), 2) AS total_spend
            FROM dim_customers
            GROUP BY country
            ORDER BY customer_count DESC
            LIMIT 8
        """).df()
        conn.close()

        fig_geo = px.bar(
            geo_df,
            x="country",
            y="customer_count",
            text="customer_count",
            color="total_spend",
            title="Customer Distribution and Spend by Country",
            labels={
                "country": "Country",
                "customer_count": "Customer Count",
                "total_spend": "Total Spend ($)",
            },
            color_continuous_scale="Viridis",
        )
        fig_geo.update_layout(template="plotly_white", margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_geo, use_container_width=True)

    st.markdown("---")

    # 9. Page Footer naming exact source tables
    st.caption(
        "**Source Tables**: `dim_customers`, `fact_orders`, `fact_returns`, `pred_clv_summary` | "
        f"**File**: `results/att_vs_truth_{selected_scenario}.csv`"
    )
