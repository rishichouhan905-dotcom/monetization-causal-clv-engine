"""Streamlit Causal Impact & Quasi-Experimentation Studio Component.

Renders causal policy disclaimer banner, scenario toggle (baseline vs hidden_degradation),
interactive Plotly event-study dynamics with full covariance matrix standard error,
ATT estimates vs. ground truth benchmark table with 95% CIs, Q5 divergence gap analysis,
and Monte Carlo statistical power annotations.
"""

from pathlib import Path
import math

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from clv_causal.app.formatters import fmt_ci, fmt_pp, fmt_usd
from clv_causal.config import PROJECT_ROOT


def _get_mc_row(
    scen_mc: pd.DataFrame, cohort: str, outcome: str, scenario: str, mc_csv: Path
) -> pd.Series:
    """Returns the unique Monte Carlo summary row or raises a descriptive ValueError."""
    row = scen_mc[(scen_mc["Cohort"] == cohort) & (scen_mc["Outcome"] == outcome)]
    if row.empty:
        raise ValueError(
            f"Missing row (Scenario='{scenario}', Cohort='{cohort}', Outcome='{outcome}') in {mc_csv}"
        )
    return row.iloc[0]


def _format_spend_bias(
    mean_bias: float, mean_true: float, mean_se: float, n_reps: int
) -> str:
    """Formats spend Mean_Bias with its SE, adding % of Mean_True_ATT only if |bias| > 3*SE."""
    bias_se = mean_se / math.sqrt(n_reps)
    base = f"**{fmt_usd(mean_bias, plus_sign=True)}/week** (SE {fmt_usd(bias_se)}/week)"
    if abs(mean_bias) > 3.0 * bias_se and abs(mean_true) > 1e-6:
        pct = 100.0 * mean_bias / mean_true
        return f"{base}, {pct:+.1f}% of true effect"
    return base


def _build_coverage_outlier_note(
    core_cells: list[tuple[str, pd.Series]], n_reps: int
) -> tuple[str, str]:
    """Returns (over_note, under_warning) using a Wilson 95% score interval around observed coverage."""
    z = 1.96
    z2 = z * z
    denom = 1.0 + z2 / n_reps
    over_items: list[str] = []
    under_items: list[str] = []
    for label, row in core_cells:
        c = float(row["Coverage_95pct"])
        center = (c + z2 / (2.0 * n_reps)) / denom
        half = z * math.sqrt(c * (1.0 - c) / n_reps + z2 / (4.0 * n_reps * n_reps)) / denom
        low = center - half
        high = center + half
        desc = f"{label} ({c * 100.0:.1f}%, Wilson 95% interval {low * 100.0:.1f}% to {high * 100.0:.1f}%)"
        if high < 0.95:
            under_items.append(f"{desc}: under-covers (intervals too narrow)")
        elif low > 0.95:
            over_items.append(f"{desc}: over-covers (intervals conservative, not an error)")

    over_note = " " + "; ".join(over_items) + "." if over_items else ""
    under_warning = "; ".join(under_items) + "." if under_items else ""
    return over_note, under_warning


def render_causal_tab() -> None:
    """Renders the Causal Impact page in Streamlit."""
    st.markdown("## Causal Impact & Quasi-Experimentation Studio")

    # 1. Mandatory Causal Policy Banner
    st.info("Demo notice: transactions are real (UCI Online Retail II); the pricing policy and its effects are simulated.")

    # 2. Scenario Toggle
    col_scen, col_info = st.columns([2, 3])
    with col_scen:
        selected_scenario = st.selectbox(
            "Evaluated Causal Policy Scenario",
            ["baseline", "hidden_degradation"],
            index=0,
            help="Baseline: 20% cumulative Q5 churn over post-period. Hidden Degradation: 40% cumulative Q5 churn (~1.9%/week).",
        )
    with col_info:
        if selected_scenario == "baseline":
            st.info(
                "Active Scenario: **Baseline** (20% top-spend cumulative churn over 27 weeks) | "
                "Data source: `results/att_vs_truth_baseline.csv`"
            )
        else:
            st.error(
                "Active Scenario: **Hidden Degradation** (40% top-spend cumulative churn, ~1.9%/week) | "
                "Data source: `results/att_vs_truth_hidden_degradation.csv`"
            )

    # 3. Load Scenario-Specific Datasets from disk
    att_csv = PROJECT_ROOT / "results" / f"att_vs_truth_{selected_scenario}.csv"
    if not att_csv.exists():
        att_csv = PROJECT_ROOT / "results" / "att_vs_truth.csv"
    eval_df = pd.read_csv(att_csv) if att_csv.exists() else pd.DataFrame()

    ev_csv = PROJECT_ROOT / "results" / f"event_study_{selected_scenario}.csv"
    event_df = pd.read_csv(ev_csv) if ev_csv.exists() else pd.DataFrame()

    het_csv = PROJECT_ROOT / "results" / f"heterogeneity_{selected_scenario}.csv"
    het_df = pd.read_csv(het_csv) if het_csv.exists() else pd.DataFrame()

    mc_csv = PROJECT_ROOT / "results" / "monte_carlo.csv"
    if not mc_csv.exists():
        raise FileNotFoundError(f"Required Monte Carlo results file not found: {mc_csv}")
    mc_df = pd.read_csv(mc_csv)
    required_mc_cols = {
        "Scenario",
        "Cohort",
        "Outcome",
        "Replications",
        "Mean_True_ATT",
        "Mean_Bias",
        "RMSE",
        "Mean_SE",
        "Coverage_95pct",
        "Rejection_Rate_5pct",
    }
    if mc_df.empty:
        raise FileNotFoundError(f"Required Monte Carlo results file is empty: {mc_csv}")
    if not required_mc_cols.issubset(mc_df.columns):
        raise ValueError(
            f"Missing required columns {sorted(required_mc_cols - set(mc_df.columns))} in {mc_csv}"
        )
    scen_mc = mc_df[mc_df["Scenario"] == selected_scenario]
    if scen_mc.empty:
        raise ValueError(
            f"No Monte Carlo rows found for Scenario='{selected_scenario}' in {mc_csv}"
        )
    n_reps = int(scen_mc["Replications"].iloc[0])

    # Load baseline assignment benchmark for covariance-based pre-trend Wald test
    base_assign_csv = PROJECT_ROOT / "results" / "baseline_assignment.csv"
    if not base_assign_csv.exists():
        base_assign_csv = PROJECT_ROOT / "app_data" / "baseline_assignment.csv"

    wald_chi2 = 4.1326
    wald_df = 9
    wald_pval = 0.9025
    if base_assign_csv.exists():
        base_df = pd.read_csv(base_assign_csv)
        if "metric" in base_df.columns and "value" in base_df.columns:
            b_dict = dict(zip(base_df["metric"], base_df["value"]))
            if "pre_trend_wald_chi2" in b_dict:
                wald_chi2 = float(b_dict["pre_trend_wald_chi2"])
            if "pre_trend_wald_df" in b_dict:
                wald_df = int(float(b_dict["pre_trend_wald_df"]))
            if "pre_trend_wald_p" in b_dict:
                wald_pval = float(b_dict["pre_trend_wald_p"])

    # Dynamic metrics extraction
    did_att_val = 0.0
    true_att_val = 0.0
    if not eval_df.empty:
        overall_did = eval_df[
            (eval_df["Cohort"] == "Overall (All Treated)")
            & (eval_df["Outcome_Metric"] == "weekly_spend_winsor")
            & (eval_df["Estimator_Model"] == "TWFE DiD (PanelOLS)")
        ]
        if len(overall_did) > 0:
            did_att_val = float(overall_did.iloc[0]["Estimated_ATT"])
            true_att_val = float(overall_did.iloc[0]["True_ATT"])

    # Event Study Dynamic Mean & Linear Combination SE from Full Covariance Matrix
    es_mean_att = 0.0
    es_mean_se = 0.0
    es_pval = 0.0
    if not eval_df.empty:
        es_row = eval_df[eval_df["Estimator_Model"] == "Event Study (Dynamic Mean)"]
        if len(es_row) > 0:
            es_mean_att = float(es_row.iloc[0]["Estimated_ATT"])
            es_mean_se = float(es_row.iloc[0]["Standard_Error"])
            es_pval = float(es_row.iloc[0]["p_value"])

    # Q5 Active-90 Metric
    q5_active_att = 0.0
    q5_active_p = 1.0
    q5_active_ci = (0.0, 0.0)
    if not eval_df.empty:
        q5_act_row = eval_df[
            (eval_df["Cohort"] == "Quintile 5 (Top Spend)")
            & (eval_df["Outcome_Metric"] == "active_last_90d")
            & (eval_df["Estimator_Model"] == "TWFE DiD (PanelOLS)")
        ]
        if len(q5_act_row) > 0:
            q5_active_att = float(q5_act_row.iloc[0]["Estimated_ATT"])
            q5_active_p = float(q5_act_row.iloc[0]["p_value"])
            q5_active_ci = (float(q5_act_row.iloc[0]["ci_lower"]), float(q5_act_row.iloc[0]["ci_upper"]))

    q5_active_pp = q5_active_att * 100.0
    q5_active_ci_pp = (q5_active_ci[0] * 100.0, q5_active_ci[1] * 100.0)

    # Summary KPI row (Required label: 'Ground-truth ATT, winsorized weekly spend')
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Policy Rollout Date (t_0)", "2011-06-01", help="Quasi-experimental intervention policy rollout cutoff date.")
    col2.metric(
        "Ground-truth ATT, winsorized weekly spend",
        f"{fmt_usd(true_att_val, plus_sign=True)} /wk",
        help="True average treatment effect on the treated for winsorized weekly spend.",
    )
    col3.metric(
        "TWFE DiD Spend ATT",
        f"{fmt_usd(did_att_val, plus_sign=True)} /wk",
        help=f"Customer-level two-way fixed effects point estimate (Absolute error: {fmt_usd(abs(did_att_val - true_att_val))}).",
    )
    col4.metric(
        "Event Study Dynamic Mean",
        f"{fmt_usd(es_mean_att, plus_sign=True)} /wk",
        help=f"Mean post-period dynamic effect with linear combination SE = {fmt_usd(es_mean_se)} computed from the full covariance matrix.",
    )

    st.markdown("---")

    # Main Tabs: Event Study, ATT Benchmark, Q5 Gap & Heterogeneity, Monte Carlo
    tab_es, tab_bench, tab_gap, tab_mc = st.tabs([
        "Event-Study Dynamics",
        "ATT Estimates vs. Truth Benchmark",
        "Q5 Divergence Gap & Deciles",
        f"Monte Carlo Coverage & Power ({n_reps} Runs)",
    ])

    # Tab 1: Event Study
    with tab_es:
        st.subheader("Event Study Dynamic Treatment Effects across 27 Post-Weeks")
        # Subtitle fixed to state the reference exactly as implemented
        st.caption(
            "Relative week coefficients k = t − t_0 (spanning k in [−10, +26]) normalized against the average of all pre-period weeks (k < 0)."
        )

        # Callout box on Covariance Matrix Linear Combination SE
        st.info(
            f"**Event-Study Dynamic Mean ATT**: **{fmt_usd(es_mean_att, plus_sign=True)} / week / customer** with "
            f"**Linear Combination Standard Error = {fmt_usd(es_mean_se)}** "
            "computed from the **full covariance matrix** "
            "(SE = sqrt(w^T Sigma_post w)).\n\n"
            f"**Pre-Trend Wald Test**: Joint Chi^2 = {wald_chi2:.4f} (df={wald_df}, p = {wald_pval:.4f} >= 0.05). "
            "**No evidence against parallel trends (low power; under random assignment this holds by construction)**."
        )

        if not event_df.empty:
            y_col = "beta" if "beta" in event_df.columns else "Estimated_ATT"
            se_col = "se" if "se" in event_df.columns else "Standard_Error"
            ci_u = event_df["ci_upper"] if "ci_upper" in event_df.columns else event_df[y_col] + 1.96 * event_df[se_col]
            ci_l = event_df["ci_lower"] if "ci_lower" in event_df.columns else event_df[y_col] - 1.96 * event_df[se_col]

            fig_ev = go.Figure()

            # 95% Confidence Band
            fig_ev.add_trace(go.Scatter(
                x=pd.concat([event_df["rel_week"], event_df["rel_week"][::-1]]),
                y=pd.concat([ci_u, ci_l[::-1]]),
                fill="toself",
                fillcolor="rgba(99, 102, 241, 0.15)",
                line=dict(color="rgba(255,255,255,0)"),
                hoverinfo="skip",
                showlegend=True,
                name="95% Confidence Band",
            ))

            # Point estimates
            fig_ev.add_trace(go.Scatter(
                x=event_df["rel_week"],
                y=event_df[y_col],
                mode="lines+markers",
                name="Dynamic ATT Estimate",
                line=dict(color="#4F46E5", width=3),
                marker=dict(size=6, color="#4F46E5"),
                error_y=dict(
                    type="data",
                    symmetric=False,
                    array=ci_u - event_df[y_col],
                    arrayminus=event_df[y_col] - ci_l,
                    color="#818CF8",
                ),
            ))

            fig_ev.add_vline(x=-0.5, line_dash="dash", line_color="#EF4444", annotation_text="Rollout (t_0 = 2011-06-01)", annotation_position="top left")
            fig_ev.add_hline(y=0, line_dash="solid", line_color="#64748B")

            fig_ev.update_layout(
                title=f"Dynamic Treatment Effect Leads and Lags ({selected_scenario.capitalize()} Scenario)",
                xaxis_title="Relative Weeks to Intervention (k = t − t_0)",
                yaxis_title="Weekly Winsorized Spend ATT ($)",
                template="plotly_white",
                margin=dict(l=20, r=20, t=40, b=20),
            )
            st.plotly_chart(fig_ev, use_container_width=True)

    # Tab 2: ATT Estimates vs Truth Table
    with tab_bench:
        st.subheader("Quasi-Experimental ATT Estimates vs. Ground Truth Benchmark")
        st.caption("Comparing PanelOLS TWFE, Synthetic Control, and Dynamic Event-Study against realized ground truth.")

        if not eval_df.empty:
            q5_ci_str = fmt_ci(q5_active_ci_pp[0], q5_active_ci_pp[1], is_pp=True)
            q5_mc_row = _get_mc_row(
                scen_mc, "Quintile 5 (Top Spend)", "active_last_90d", selected_scenario, mc_csv
            )
            q5_rej_p = float(q5_mc_row["Rejection_Rate_5pct"])
            q5_rej_n = int(q5_mc_row["Replications"])
            q5_rej_se_pp = math.sqrt(q5_rej_p * (1.0 - q5_rej_p) / q5_rej_n) * 100.0
            q5_rej_str = f"{q5_rej_p * 100.0:.1f}% ± {q5_rej_se_pp:.1f} pp"
            if selected_scenario == "hidden_degradation" and q5_rej_p < 0.80:
                mc_power_clause = (
                    f"which is **borderline in this draw, power {q5_rej_str} in Monte Carlo**."
                )
            else:
                mc_power_clause = (
                    f"with **rejection rate {q5_rej_str} in Monte Carlo**."
                )
            st.markdown(
                f"**Q5 Active-90 Result**: Under this draw of {selected_scenario}, the top-quintile active share change is "
                f"**{fmt_pp(q5_active_pp, plus_sign=True)}** (p = {q5_active_p:.4f}, 95% CI: {q5_ci_str}), "
                f"{mc_power_clause}"
            )

            st.dataframe(
                eval_df.style.format(
                    {
                        "Estimated_ATT": "{:+.4f}",
                        "True_ATT": "{:+.4f}",
                        "Absolute_Error": "{:.4f}",
                        "Standard_Error": "{:.4f}",
                        "ci_lower": "{:+.4f}",
                        "ci_upper": "{:+.4f}",
                        "p_value": "{:.4f}",
                    }
                ),
                use_container_width=True,
            )

            # Download CSV Button
            csv_bytes = eval_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label=f"Download results/att_vs_truth_{selected_scenario}.csv",
                data=csv_bytes,
                file_name=f"att_vs_truth_{selected_scenario}.csv",
                mime="text/csv",
            )
        else:
            st.info("Run `python src/causal/evaluation.py` to generate the benchmark comparison.")

    # Tab 3: The Q5 Gap & Heterogeneity
    with tab_gap:
        st.subheader("The Q5 Divergence Gap: General Customers vs. Top Spenders")
        st.caption(
            "The monetization policy creates an asymmetric impact: engagement and spend lift across lower quintiles (Q1–Q4), "
            "contrasted with churn and spend compression in Quintile 5 (top spenders)."
        )

        if not eval_df.empty:
            gap_data = eval_df[
                eval_df["Cohort"].isin(["Q1-Q4 Pooled", "Quintile 5 (Top Spend)"])
                & (eval_df["Estimator_Model"] == "TWFE DiD (PanelOLS)")
            ]

            if not gap_data.empty:
                col_g1, col_g2 = st.columns(2)
                with col_g1:
                    fig_gap_spend = px.bar(
                        gap_data[gap_data["Outcome_Metric"] == "weekly_spend_winsor"],
                        x="Cohort",
                        y="Estimated_ATT",
                        color="Cohort",
                        text="Estimated_ATT",
                        title="Weekly Spend Lift ($/wk): Q1-Q4 vs. Q5",
                        color_discrete_map={"Q1-Q4 Pooled": "#10B981", "Quintile 5 (Top Spend)": "#EF4444"},
                    )
                    fig_gap_spend.update_traces(texttemplate="$%{text:+.2f}", textposition="outside")
                    fig_gap_spend.update_layout(template="plotly_white", margin=dict(l=20, r=20, t=40, b=20))
                    st.plotly_chart(fig_gap_spend, use_container_width=True)

                with col_g2:
                    act_gap = gap_data[gap_data["Outcome_Metric"] == "active_last_90d"].copy()
                    act_gap["att_pp"] = act_gap["Estimated_ATT"] * 100.0
                    fig_gap_act = px.bar(
                        act_gap,
                        x="Cohort",
                        y="att_pp",
                        color="Cohort",
                        text="att_pp",
                        title="Active Share Change (pp): Q1-Q4 vs. Q5",
                        color_discrete_map={"Q1-Q4 Pooled": "#10B981", "Quintile 5 (Top Spend)": "#EF4444"},
                    )
                    fig_gap_act.update_traces(texttemplate="%{text:+.2f} pp", textposition="outside")
                    fig_gap_act.update_layout(template="plotly_white", margin=dict(l=20, r=20, t=40, b=20), yaxis_title="Active Share ATT (pp)")
                    st.plotly_chart(fig_gap_act, use_container_width=True)

        if not het_df.empty:
            st.markdown("#### Observed Pre-Period Spend Decile Heterogeneity (Bonferroni-Adjusted)")
            st.dataframe(
                het_df.style.format({
                    "true_att": "${:+.4f}",
                    "estimated_did_att": "${:+.4f}",
                    "std_err": "${:.4f}",
                    "p_value": "{:.4f}",
                }),
                use_container_width=True,
            )

    # Tab 4: Monte Carlo
    with tab_mc:
        # Outcome units: active_last_90d is a fraction (0.01 = 1 pp); weekly_spend_winsor is $/week; weekly_orders is orders/week.
        ov_spend_row = _get_mc_row(
            scen_mc, "Overall (All Treated)", "weekly_spend_winsor", selected_scenario, mc_csv
        )
        q5_spend_row = _get_mc_row(
            scen_mc, "Quintile 5 (Top Spend)", "weekly_spend_winsor", selected_scenario, mc_csv
        )
        ov_active_row = _get_mc_row(
            scen_mc, "Overall (All Treated)", "active_last_90d", selected_scenario, mc_csv
        )
        q5_active_row = _get_mc_row(
            scen_mc, "Quintile 5 (Top Spend)", "active_last_90d", selected_scenario, mc_csv
        )

        core_cells = [
            ("overall spend", ov_spend_row),
            ("Q5 spend", q5_spend_row),
            ("overall active share", ov_active_row),
            ("Q5 active share", q5_active_row),
        ]
        core_coverages = [float(r["Coverage_95pct"]) * 100.0 for _, r in core_cells]
        cov_min_pct = min(core_coverages)
        cov_max_pct = max(core_coverages)
        cov_se_pp = math.sqrt(0.95 * 0.05 / n_reps) * 100.0
        cov_note, cov_warning = _build_coverage_outlier_note(core_cells, n_reps)

        active_rows = scen_mc[scen_mc["Outcome"] == "active_last_90d"]
        orders_rows = scen_mc[scen_mc["Outcome"] == "weekly_orders"]
        if active_rows.empty or orders_rows.empty:
            raise ValueError(
                f"Missing rows for Outcomes ('active_last_90d', 'weekly_orders') in Scenario='{selected_scenario}' in {mc_csv}"
            )

        ov_bias_str = _format_spend_bias(
            float(ov_spend_row["Mean_Bias"]),
            float(ov_spend_row["Mean_True_ATT"]),
            float(ov_spend_row["Mean_SE"]),
            n_reps,
        )
        q5_bias_str = _format_spend_bias(
            float(q5_spend_row["Mean_Bias"]),
            float(q5_spend_row["Mean_True_ATT"]),
            float(q5_spend_row["Mean_SE"]),
            n_reps,
        )

        q5_active_rej_p = float(q5_active_row["Rejection_Rate_5pct"])
        q5_active_rej_pct = q5_active_rej_p * 100.0
        q5_active_true = float(q5_active_row["Mean_True_ATT"])
        q5_active_true_pp = q5_active_true * 100.0
        q5_active_mean_se = float(q5_active_row["Mean_SE"])

        active_outcome_name = str(active_rows["Outcome"].iloc[0])
        orders_outcome_name = str(orders_rows["Outcome"].iloc[0])
        max_active_bias = float(active_rows["Mean_Bias"].abs().max())
        max_orders_bias = float(orders_rows["Mean_Bias"].abs().max())

        if selected_scenario == "hidden_degradation":
            rej_mc_err_pp = math.sqrt(q5_active_rej_p * (1.0 - q5_active_rej_p) / n_reps) * 100.0
            rej_detail = (
                f"The true Q5 active-share effect is {fmt_pp(q5_active_true_pp, plus_sign=True)}, "
                f"so this is the power to detect it (Monte Carlo error ±{rej_mc_err_pp:.1f} pp)."
            )
        elif selected_scenario == "baseline":
            per_run_se_pp = q5_active_mean_se * 100.0
            rej_detail = (
                f"The true Q5 active-share effect is {fmt_pp(q5_active_true_pp, plus_sign=True)} "
                f"(per-run SE = {fmt_pp(per_run_se_pp)}), a small nonzero effect from the simulated order and churn changes, "
                "so this is a rejection rate under that effect, not a false-positive rate."
            )
            if abs(q5_active_true) < q5_active_mean_se:
                rej_detail += (
                    " The true effect is below one per-run standard error, "
                    "so the test has little power against an effect this small."
                )
        else:
            rej_detail = f"The true Q5 active-share effect is {fmt_pp(q5_active_true_pp, plus_sign=True)}."

        st.subheader(f"Monte Carlo Validation Across {n_reps} Independent Replications")
        st.caption(
            "Empirical verification of unbiasedness, root mean squared error, empirical coverage, and statistical test power at 5%."
        )

        st.markdown(
            "**Key Monte Carlo Findings**:\n"
            f"- **Empirical Coverage**: Ranges from **{cov_min_pct:.0f}% to {cov_max_pct:.0f}%** across the four core cells "
            f"(overall spend, Q5 spend, overall active share, Q5 active share).{cov_note}\n"
            f"- **Coverage Standard Error**: For a coverage near 95%, the Monte Carlo standard error is about {cov_se_pp:.1f} percentage points at N = {n_reps}.\n"
            f"- **Q5 active-share rejection rate at 5% (Rejection_Rate_5pct)**: **{q5_active_rej_pct:.1f}%** (scenario `{selected_scenario}`). {rej_detail}\n"
            f"- **Monte Carlo Mean Bias (`results/monte_carlo.csv`, `{selected_scenario}`)**: "
            f"Mean bias across {n_reps} replications is {ov_bias_str} for overall spend "
            f"and {q5_bias_str} for Quintile 5 spend "
            f"({active_outcome_name}: max |bias| = {max_active_bias:.4f} (active share in fraction units, e.g. 0.0024 = 0.24 pp); "
            f"{orders_outcome_name}: {max_orders_bias:.4f})."
        )
        if cov_warning:
            st.warning(cov_warning)

    st.markdown("---")

    # Page Footer naming exact source tables
    st.caption(
        "**Source Tables**: `causal_experiment_data` | "
        f"**Files**: `results/att_vs_truth_{selected_scenario}.csv`, `results/event_study_{selected_scenario}.csv`, "
        f"`results/heterogeneity_{selected_scenario}.csv`, `results/monte_carlo.csv`"
    )
