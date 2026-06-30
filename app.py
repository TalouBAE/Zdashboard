from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"

st.set_page_config(
    page_title="Cardiometabolic Risk Intelligence",
    page_icon="::",
    layout="wide",
    initial_sidebar_state="expanded",
)

PASSWORD = "CARDIO2026"

INDICATOR_LABELS = {
    "diabetes_prev": "Adult diabetes prevalence",
    "adult_obesity": "Adult obesity prevalence",
    "physical_inactivity": "No leisure-time physical activity",
    "aerobic_guideline": "Meets aerobic activity guideline",
    "low_fruit": "Fruit intake less than daily",
    "low_vegetables": "Vegetable intake less than daily",
    "high_bp": "High blood pressure prevalence",
    "high_cholesterol": "High cholesterol prevalence",
    "diabetes_mortality": "Diabetes mortality",
    "dka_mortality": "Diabetic ketoacidosis mortality",
    "heart_mortality": "Heart disease mortality",
    "chd_mortality": "Coronary heart disease mortality",
    "stroke_mortality": "Stroke mortality",
    "heart_failure_hosp": "Heart failure hospitalization, Medicare 65+",
    "eskd_incidence": "Treated end-stage kidney disease incidence",
    "gestational_diabetes": "Gestational diabetes prevalence",
    "bp_medication": "Medication for high blood pressure",
    "chol_medication": "Medication for high cholesterol",
    "risk_index_score": "Composite cardiometabolic strain index",
}

INDICATOR_UNITS = {
    "diabetes_prev": "%",
    "adult_obesity": "%",
    "physical_inactivity": "%",
    "aerobic_guideline": "%",
    "low_fruit": "%",
    "low_vegetables": "%",
    "high_bp": "%",
    "high_cholesterol": "%",
    "diabetes_mortality": "per 100,000",
    "dka_mortality": "per 100,000",
    "heart_mortality": "per 100,000",
    "chd_mortality": "per 100,000",
    "stroke_mortality": "per 100,000",
    "heart_failure_hosp": "per 100,000",
    "eskd_incidence": "per 1,000,000",
    "gestational_diabetes": "%",
    "bp_medication": "%",
    "chol_medication": "%",
    "risk_index_score": "0-100",
}

DOMAIN_COLORS = {
    "Disease burden": "#22d3ee",
    "Risk factor": "#fb923c",
    "Comorbidity": "#8b5cf6",
    "Mortality": "#f43f5e",
    "Complication": "#facc15",
    "Utilization": "#14b8a6",
    "Diet": "#38bdf8",
    "Care process": "#a3e635",
    "Maternal health": "#f472b6",
    "Protective behavior": "#2dd4bf",
}

PLOT_TEMPLATE = "plotly_dark"
COLOR_SCALE = [[0, "#10243a"], [0.25, "#155e75"], [0.45, "#22d3ee"], [0.65, "#facc15"], [0.82, "#fb923c"], [1, "#f43f5e"]]


def style_page() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&display=swap');
        html, body, [class*="css"] { font-family: Inter, system-ui, -apple-system, BlinkMacSystemFont, sans-serif; }
        .stApp {
            background:
                radial-gradient(circle at 18% 12%, rgba(34,211,238,0.16), transparent 34%),
                radial-gradient(circle at 82% 3%, rgba(251,146,60,0.11), transparent 28%),
                linear-gradient(135deg, #06111f 0%, #091827 46%, #07101b 100%);
            color: #edf7ff;
        }
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, rgba(7,17,31,0.98), rgba(12,27,43,0.98));
            border-right: 1px solid rgba(34,211,238,0.25);
        }
        div[data-testid="stMetric"] {
            background: rgba(12,27,43,0.82);
            border: 1px solid rgba(34,211,238,0.22);
            border-radius: 8px;
            padding: 14px 16px;
            box-shadow: 0 0 22px rgba(34,211,238,0.06);
        }
        .hero {
            border: 1px solid rgba(34,211,238,0.28);
            background: linear-gradient(135deg, rgba(12,27,43,0.92), rgba(8,23,38,0.80));
            border-radius: 8px;
            padding: 22px 24px;
            margin-bottom: 14px;
            box-shadow: 0 0 34px rgba(34,211,238,0.08);
        }
        .hero h1 { margin: 0; font-size: 2.45rem; letter-spacing: 0; color: #edf7ff; }
        .hero p { color: #9bb2c8; margin: 8px 0 0; font-size: 1.02rem; }
        .chip-row { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 14px; }
        .chip {
            border: 1px solid rgba(34,211,238,0.36);
            background: rgba(7,17,31,0.62);
            color: #dff8ff;
            border-radius: 999px;
            padding: 6px 10px;
            font-size: 0.78rem;
            font-weight: 700;
        }
        .insight {
            border-left: 4px solid #22d3ee;
            background: rgba(12,27,43,0.74);
            padding: 13px 15px;
            border-radius: 8px;
            color: #dbeafe;
            min-height: 86px;
        }
        .insight b { color: #67e8f9; }
        .small-note { color: #9bb2c8; font-size: 0.86rem; }
        .dataframe th { background-color: #0b1f33 !important; color: #edf7ff !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def load_data() -> dict[str, pd.DataFrame]:
    latest = pd.read_csv(DATA / "latest_state_cardiometabolic_panel.csv")
    trends = pd.read_csv(DATA / "state_year_indicator_panel.csv")
    trend_summary = pd.read_csv(DATA / "trend_summary_state_means.csv")
    sex = pd.read_csv(DATA / "demographic_sex_summary.csv")
    age = pd.read_csv(DATA / "demographic_age_summary.csv")
    race = pd.read_csv(DATA / "demographic_race_summary.csv")
    model = pd.read_csv(DATA / "model_state_year_predictions.csv")
    feature_importance = pd.read_csv(DATA / "model_feature_importance.csv")
    completeness = pd.read_csv(DATA / "indicator_metadata_completeness.csv")
    regional = pd.read_csv(DATA / "regional_summary.csv")
    return {
        "latest": latest,
        "trends": trends,
        "trend_summary": trend_summary,
        "sex": sex,
        "age": age,
        "race": race,
        "model": model,
        "feature_importance": feature_importance,
        "completeness": completeness,
        "regional": regional,
    }


def require_password() -> bool:
    if "authenticated" not in st.session_state:
        st.session_state.authenticated = False
    if st.session_state.authenticated:
        return True
    style_page()
    st.markdown(
        """
        <div class="hero">
          <h1>Cardiometabolic Risk Intelligence</h1>
          <p>Protected consultant dashboard for the MSBA382 Healthcare Analytics individual project.</p>
          <div class="chip-row">
            <span class="chip">CDC CDI</span>
            <span class="chip">50 states + DC</span>
            <span class="chip">age / sex / race strata</span>
            <span class="chip">risk index</span>
            <span class="chip">predictive model</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    password = st.text_input("Dashboard password", type="password", placeholder="Enter password")
    if st.button("Unlock dashboard", use_container_width=True):
        if password == PASSWORD:
            st.session_state.authenticated = True
            st.rerun()
        else:
            st.error("Incorrect password.")
    st.caption("Password for submission review: CARDIO2026")
    return False


def header() -> None:
    st.markdown(
        """
        <div class="hero">
          <h1>Cardiometabolic Risk Intelligence</h1>
          <p>U.S. diabetes burden, risk-factor clustering, demographic inequities, geographic strain, and predictive surveillance using CDC Chronic Disease Indicators.</p>
          <div class="chip-row">
            <span class="chip">Diabetes</span>
            <span class="chip">Obesity</span>
            <span class="chip">Inactivity</span>
            <span class="chip">Hypertension</span>
            <span class="chip">Cholesterol</span>
            <span class="chip">Mortality</span>
            <span class="chip">Kidney disease</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def metric_cards(latest: pd.DataFrame) -> None:
    cols = st.columns(5)
    specs = [
        ("Adult diabetes", "diabetes_prev", "mean"),
        ("Adult obesity", "adult_obesity", "mean"),
        ("High BP", "high_bp", "mean"),
        ("Diabetes mortality", "diabetes_mortality", "mean"),
        ("Critical strain states", "risk_index_score", "critical"),
    ]
    for col, (label, key, mode) in zip(cols, specs):
        if mode == "critical":
            val = int((latest["risk_tier"] == "Critical strain").sum())
            col.metric(label, f"{val}", "top quartile")
        else:
            mean = latest[key].mean()
            year_col = f"{key}_year"
            year = int(latest[year_col].max()) if year_col in latest else None
            col.metric(label, f"{mean:.1f} {INDICATOR_UNITS[key]}", f"latest {year}")


def sidebar_filters(latest: pd.DataFrame) -> tuple[pd.DataFrame, list[str], str, int]:
    st.sidebar.title("Controls")
    st.sidebar.caption("Use filters to move from national surveillance to state-level interpretation.")
    regions = st.sidebar.multiselect("Region", sorted(latest["region"].unique()), default=sorted(latest["region"].unique()))
    region_filtered = latest[latest["region"].isin(regions)]
    states = st.sidebar.multiselect(
        "States",
        region_filtered["locationdesc"].sort_values().tolist(),
        default=region_filtered["locationdesc"].sort_values().tolist(),
    )
    filtered = region_filtered[region_filtered["locationdesc"].isin(states)]
    indicator_options = [
        "risk_index_score",
        "diabetes_prev",
        "adult_obesity",
        "physical_inactivity",
        "high_bp",
        "high_cholesterol",
        "diabetes_mortality",
        "heart_mortality",
        "stroke_mortality",
        "eskd_incidence",
        "heart_failure_hosp",
    ]
    indicator = st.sidebar.selectbox("Primary indicator", indicator_options, format_func=lambda x: INDICATOR_LABELS[x])
    top_n = st.sidebar.slider("Ranking depth", 5, 20, 10)
    compare_states = st.sidebar.multiselect(
        "Trend comparison states",
        latest["locationdesc"].sort_values().tolist(),
        default=["Mississippi", "Louisiana", "West Virginia", "Vermont", "Colorado"],
    )
    return filtered, compare_states, indicator, top_n


def indicator_year_text(latest: pd.DataFrame, indicator: str) -> str:
    year_col = f"{indicator}_year"
    if year_col in latest:
        years = latest[year_col].dropna().astype(int)
        if len(years):
            if years.min() == years.max():
                return str(years.max())
            return f"{years.min()}-{years.max()}"
    return "latest"


def choropleth(latest: pd.DataFrame, indicator: str) -> go.Figure:
    fig = go.Figure(
        go.Choropleth(
            locations=latest["locationabbr"],
            z=latest[indicator],
            locationmode="USA-states",
            colorscale=COLOR_SCALE,
            marker_line_color="#06111f",
            marker_line_width=0.8,
            colorbar_title=INDICATOR_UNITS[indicator],
            customdata=np.stack([latest["locationdesc"], latest["risk_tier"].astype(str)], axis=-1),
            hovertemplate="<b>%{customdata[0]}</b><br>"
            + INDICATOR_LABELS[indicator]
            + ": %{z:.2f} "
            + INDICATOR_UNITS[indicator]
            + "<br>Risk tier: %{customdata[1]}<extra></extra>",
        )
    )
    fig.update_layout(
        template=PLOT_TEMPLATE,
        geo_scope="usa",
        height=480,
        margin=dict(l=0, r=0, t=44, b=0),
        title=f"{INDICATOR_LABELS[indicator]} | {indicator_year_text(latest, indicator)}",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def ranking_chart(latest: pd.DataFrame, indicator: str, top_n: int) -> go.Figure:
    top = latest.nlargest(top_n, indicator).sort_values(indicator)
    fig = px.bar(
        top,
        x=indicator,
        y="locationdesc",
        orientation="h",
        color=indicator,
        color_continuous_scale=COLOR_SCALE,
        labels={indicator: INDICATOR_UNITS[indicator], "locationdesc": ""},
        template=PLOT_TEMPLATE,
        height=480,
    )
    fig.update_layout(
        title=f"Top {top_n} states by {INDICATOR_LABELS[indicator]}",
        margin=dict(l=10, r=10, t=60, b=30),
        coloraxis_showscale=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def command_center(latest: pd.DataFrame, filtered: pd.DataFrame, indicator: str, top_n: int) -> None:
    metric_cards(latest)
    st.markdown("")
    c1, c2 = st.columns([1.35, 0.9])
    with c1:
        st.plotly_chart(choropleth(filtered, indicator), use_container_width=True)
    with c2:
        st.plotly_chart(ranking_chart(filtered, indicator, top_n), use_container_width=True)

    top_state = latest.sort_values("risk_index_score", ascending=False).iloc[0]
    low_state = latest.sort_values("risk_index_score").iloc[0]
    st.markdown(
        f"""
        <div class="insight">
        <b>Executive signal:</b> {top_state.locationdesc} is the highest composite strain geography
        ({top_state.risk_index_score:.1f}/100), combining diabetes prevalence, obesity, inactivity,
        hypertension, mortality, heart failure hospitalization, and kidney-disease incidence.
        {low_state.locationdesc} is the lowest composite strain geography ({low_state.risk_index_score:.1f}/100).
        </div>
        """,
        unsafe_allow_html=True,
    )


def geography_tab(latest: pd.DataFrame, filtered: pd.DataFrame, indicator: str, top_n: int) -> None:
    c1, c2 = st.columns([1.1, 1])
    with c1:
        fig = px.scatter(
            filtered,
            x="adult_obesity",
            y="diabetes_prev",
            size="risk_index_score",
            color="region",
            hover_name="locationdesc",
            text="locationabbr",
            template=PLOT_TEMPLATE,
            labels={"adult_obesity": "Adult obesity (%)", "diabetes_prev": "Adult diabetes (%)", "risk_index_score": "Risk score"},
            height=520,
            color_discrete_sequence=["#22d3ee", "#fb923c", "#8b5cf6", "#14b8a6"],
        )
        fig.update_traces(textposition="top center")
        fig.update_layout(title="Risk-factor coupling: obesity vs diabetes", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        region_cols = ["diabetes_prev", "adult_obesity", "physical_inactivity", "high_bp", "high_cholesterol", "risk_index_score"]
        long = filtered.melt(id_vars=["locationdesc", "region"], value_vars=region_cols, var_name="indicator_id", value_name="value")
        long["indicator"] = long["indicator_id"].map(INDICATOR_LABELS)
        fig = px.box(
            long,
            x="indicator",
            y="value",
            color="region",
            points="all",
            template=PLOT_TEMPLATE,
            height=520,
            labels={"value": "Value", "indicator": ""},
            color_discrete_sequence=["#22d3ee", "#fb923c", "#8b5cf6", "#14b8a6"],
        )
        fig.update_layout(title="Regional distribution and within-region spread", xaxis_tickangle=-20, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
    st.dataframe(
        filtered[["locationdesc", "region", "risk_tier", "risk_index_score", "diabetes_prev", "adult_obesity", "physical_inactivity", "high_bp", "diabetes_mortality", "heart_mortality"]]
        .sort_values("risk_index_score", ascending=False)
        .head(top_n * 2),
        use_container_width=True,
        hide_index=True,
    )


def trends_tab(trends: pd.DataFrame, trend_summary: pd.DataFrame, compare_states: list[str]) -> None:
    options = ["diabetes_prev", "adult_obesity", "physical_inactivity", "high_bp", "high_cholesterol", "diabetes_mortality", "heart_mortality", "stroke_mortality"]
    chosen = st.multiselect("Trend indicators", options, default=["diabetes_prev", "adult_obesity", "high_bp", "high_cholesterol"], format_func=lambda x: INDICATOR_LABELS[x])
    c1, c2 = st.columns([1.15, 0.85])
    with c1:
        sub = trend_summary[trend_summary["indicator_id"].isin(chosen)].copy()
        fig = px.line(
            sub,
            x="yearstart",
            y="state_mean",
            color="short_label",
            markers=True,
            template=PLOT_TEMPLATE,
            labels={"yearstart": "Year", "state_mean": "State mean", "short_label": ""},
            height=500,
            color_discrete_sequence=["#22d3ee", "#fb923c", "#facc15", "#8b5cf6", "#14b8a6", "#f43f5e"],
        )
        fig.update_layout(title="National pattern from state means", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        selected_state_rows = trends[(trends["locationdesc"].isin(compare_states)) & (trends["indicator_id"] == "diabetes_prev")]
        fig = px.line(
            selected_state_rows,
            x="yearstart",
            y="datavalue",
            color="locationdesc",
            markers=True,
            template=PLOT_TEMPLATE,
            labels={"yearstart": "Year", "datavalue": "Diabetes prevalence (%)", "locationdesc": ""},
            height=500,
            color_discrete_sequence=["#22d3ee", "#fb923c", "#8b5cf6", "#14b8a6", "#f43f5e"],
        )
        fig.update_layout(title="Selected-state diabetes trajectories", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

    delta = (
        trends[trends["indicator_id"] == "diabetes_prev"]
        .sort_values(["locationabbr", "yearstart"])
        .groupby("locationabbr")
        .agg(locationdesc=("locationdesc", "last"), region=("region", "last"), first_year=("yearstart", "first"), last_year=("yearstart", "last"), first=("datavalue", "first"), last=("datavalue", "last"))
        .reset_index()
    )
    delta["absolute_change"] = delta["last"] - delta["first"]
    fig = px.bar(
        delta.nlargest(12, "absolute_change").sort_values("absolute_change"),
        x="absolute_change",
        y="locationdesc",
        orientation="h",
        color="absolute_change",
        color_continuous_scale=COLOR_SCALE,
        template=PLOT_TEMPLATE,
        labels={"absolute_change": "percentage-point change", "locationdesc": ""},
        height=430,
    )
    fig.update_layout(title="Largest increases in diabetes prevalence over available period", coloraxis_showscale=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True)


def demographics_tab(sex: pd.DataFrame, age: pd.DataFrame, race: pd.DataFrame) -> None:
    c1, c2 = st.columns([1, 1])
    with c1:
        sex_keep = ["diabetes_prev", "adult_obesity", "physical_inactivity", "high_bp", "high_cholesterol"]
        sex_plot = sex[sex["indicator_id"].isin(sex_keep)].copy()
        sex_plot["indicator"] = sex_plot["indicator_id"].map(INDICATOR_LABELS)
        fig = px.bar(
            sex_plot,
            x="indicator",
            y="mean_value",
            color="stratification1",
            barmode="group",
            template=PLOT_TEMPLATE,
            labels={"mean_value": "Mean state prevalence (%)", "indicator": "", "stratification1": ""},
            height=500,
            color_discrete_map={"Female": "#22d3ee", "Male": "#fb923c"},
        )
        fig.update_layout(title="Sex distribution across major risk signals", xaxis_tickangle=-20, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        age_keep = ["diabetes_crude_age", "adult_obesity_age", "physical_inactivity_age", "high_bp_age", "high_cholesterol_age"]
        age_plot = age[age["indicator_id"].isin(age_keep)].copy()
        order = ["Age 18-44", "Age 45-64", "Age >=65"]
        age_plot = age_plot[age_plot["stratification1"].isin(order)]
        age_plot["stratification1"] = pd.Categorical(age_plot["stratification1"], order, ordered=True)
        fig = px.line(
            age_plot.sort_values("stratification1"),
            x="stratification1",
            y="mean_value",
            color="short_label",
            markers=True,
            template=PLOT_TEMPLATE,
            labels={"mean_value": "Mean state crude prevalence (%)", "stratification1": "", "short_label": ""},
            height=500,
            color_discrete_sequence=["#22d3ee", "#fb923c", "#facc15", "#8b5cf6", "#14b8a6"],
        )
        fig.update_layout(title="Age gradient: disease burden and risk behavior", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

    race_keep = ["diabetes_prev", "adult_obesity", "physical_inactivity", "high_bp", "high_cholesterol"]
    race_plot = race[(race["indicator_id"].isin(race_keep)) & (race["states"] >= 15)].copy()
    race_plot["indicator"] = race_plot["indicator_id"].map(lambda x: INDICATOR_LABELS[x].replace(" prevalence", "").replace("No leisure-time ", ""))
    pivot = race_plot.pivot_table(index="stratification1", columns="indicator", values="mean_value")
    fig = px.imshow(
        pivot,
        text_auto=".1f",
        color_continuous_scale="mako_r",
        aspect="auto",
        template=PLOT_TEMPLATE,
        height=520,
        labels=dict(color="%"),
    )
    fig.update_layout(title="Race/ethnicity heatmap where reporting is sufficiently available", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown(
        "<div class='small-note'>Race/ethnicity strata with very sparse state reporting are suppressed in this heatmap; detailed tables remain in the processed data files.</div>",
        unsafe_allow_html=True,
    )


def prediction_tab(latest: pd.DataFrame, model: pd.DataFrame, importance: pd.DataFrame) -> None:
    cols = ["diabetes_prev", "adult_obesity", "physical_inactivity", "high_bp", "high_cholesterol", "diabetes_mortality", "heart_mortality", "stroke_mortality", "eskd_incidence"]
    corr = latest[cols].corr()
    corr.index = [INDICATOR_LABELS[c].replace(" prevalence", "").replace("Adult ", "") for c in cols]
    corr.columns = corr.index
    c1, c2 = st.columns([1, 1])
    with c1:
        fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, template=PLOT_TEMPLATE, height=520)
        fig.update_layout(title="Risk network: indicator correlations", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = px.scatter(
            model,
            x="diabetes_prev",
            y="ridge_predicted_diabetes_prev",
            color="region",
            hover_name="locationdesc",
            template=PLOT_TEMPLATE,
            labels={"diabetes_prev": "Observed diabetes (%)", "ridge_predicted_diabetes_prev": "Predicted diabetes (%)"},
            height=520,
            color_discrete_sequence=["#22d3ee", "#fb923c", "#8b5cf6", "#14b8a6"],
        )
        lo = min(model["diabetes_prev"].min(), model["ridge_predicted_diabetes_prev"].min())
        hi = max(model["diabetes_prev"].max(), model["ridge_predicted_diabetes_prev"].max())
        fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(color="#fb923c", dash="dash"), name="perfect fit"))
        fig.update_layout(title="Cross-validated diabetes prevalence prediction", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

    c3, c4 = st.columns([0.75, 1.25])
    with c3:
        fig = px.bar(
            importance.sort_values("importance"),
            x="importance",
            y="label",
            orientation="h",
            template=PLOT_TEMPLATE,
            color="importance",
            color_continuous_scale=COLOR_SCALE,
            labels={"label": "", "importance": "Importance"},
            height=420,
        )
        fig.update_layout(title="Feature importance", coloraxis_showscale=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
    with c4:
        st.subheader("What-if prevalence estimator")
        st.caption("Ecological model: predicts state-level adult diabetes prevalence, not individual diagnosis.")
        features = ["adult_obesity", "physical_inactivity", "high_bp", "high_cholesterol"]
        X = model[features + ["yearstart"]]
        y = model["diabetes_prev"]
        reg = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 25))).fit(X, y)
        sliders = {}
        s_cols = st.columns(2)
        for i, feat in enumerate(features):
            with s_cols[i % 2]:
                sliders[feat] = st.slider(
                    INDICATOR_LABELS[feat],
                    float(latest[feat].min()),
                    float(latest[feat].max()),
                    float(latest[feat].median()),
                    step=0.1,
                )
        pred_year = st.slider("Reference year", int(model["yearstart"].min()), int(model["yearstart"].max()), int(model["yearstart"].max()))
        scenario = pd.DataFrame([{**sliders, "yearstart": pred_year}])
        pred = reg.predict(scenario)[0]
        st.metric("Estimated adult diabetes prevalence", f"{pred:.1f}%")
        st.markdown(
            "<div class='small-note'>Interpretation: a planning signal for state surveillance. The model is useful for triage and hypothesis generation, not causal attribution.</div>",
            unsafe_allow_html=True,
        )


def methods_tab(completeness: pd.DataFrame, regional: pd.DataFrame) -> None:
    st.subheader("Data source and variable architecture")
    st.write(
        "The dashboard uses CDC U.S. Chronic Disease Indicators. Rows are long-form observations by year, geography, topic, question, value type, value, confidence limits, and stratification category. "
        "The analytic extract keeps diabetes, cardiovascular disease, nutrition/physical activity/weight status, and chronic kidney disease indicators."
    )
    c1, c2 = st.columns([1, 1])
    with c1:
        st.dataframe(completeness, hide_index=True, use_container_width=True)
    with c2:
        st.dataframe(regional, hide_index=True, use_container_width=True)
    st.subheader("Composite index logic")
    st.write(
        "The composite strain index standardizes adverse indicators across states and averages available z-scores. Components include diabetes prevalence, diabetes mortality, DKA mortality, adult obesity, inactivity, low fruit and vegetable intake, high blood pressure, high cholesterol, heart disease and stroke mortality, heart failure hospitalization, and treated end-stage kidney disease incidence. The final score is expressed as a percentile from 0 to 100."
    )
    st.subheader("Limitations")
    st.write(
        "The analysis is ecological and state-level. It does not diagnose individuals, infer causality, or replace clinical registries. Some indicators have different latest years, so the dashboard explicitly labels latest available year and uses panel data for trend/model views."
    )


def main() -> None:
    if not require_password():
        return
    style_page()
    data = load_data()
    latest = data["latest"]
    filtered, compare_states, indicator, top_n = sidebar_filters(latest)
    header()

    tabs = st.tabs(["Command Center", "Geography", "Trends", "Demographics", "Prediction", "Methods"])
    with tabs[0]:
        command_center(latest, filtered, indicator, top_n)
    with tabs[1]:
        geography_tab(latest, filtered, indicator, top_n)
    with tabs[2]:
        trends_tab(data["trends"], data["trend_summary"], compare_states)
    with tabs[3]:
        demographics_tab(data["sex"], data["age"], data["race"])
    with tabs[4]:
        prediction_tab(latest, data["model"], data["feature_importance"])
    with tabs[5]:
        methods_tab(data["completeness"], data["regional"])


if __name__ == "__main__":
    main()
