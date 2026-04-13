"""
app.py  —  Streamlit Dashboard
================================
Dengue Outbreak Risk Prediction Project
-----------------------------------------
Interactive dashboard that lets the user:
  - Select a state and year
  - Adjust environmental / case inputs
  - See Bayesian Network outbreak probability
  - See Logistic Regression prediction
  - Explore charts

Run:  streamlit run app.py
"""

import os
import sys
import warnings
import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# ── Path setup ────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

DATA_PATH = os.path.join(BASE_DIR, "data", "processed_dengue.csv")
OUT_DIR   = os.path.join(BASE_DIR, "outputs")

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Dengue Outbreak Risk Predictor",
    page_icon="🦟",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.hero-title {
    font-size: 2.4rem; font-weight: 700;
    background: linear-gradient(135deg, #e74c3c, #f39c12);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    padding-bottom: 4px;
}
.subtitle { color: #888; font-size: 1rem; margin-top: -10px; }

.risk-card {
    border-radius: 16px; padding: 24px 28px; margin: 10px 0;
    text-align: center; font-size: 2rem; font-weight: 700;
    box-shadow: 0 4px 20px rgba(0,0,0,0.15);
}
.risk-Low    { background: linear-gradient(135deg, #1abc9c, #2ecc71); color: white; }
.risk-Medium { background: linear-gradient(135deg, #f39c12, #e67e22); color: white; }
.risk-High   { background: linear-gradient(135deg, #c0392b, #e74c3c); color: white; }

.metric-box {
    background: #1e1e2e; border-radius: 12px; padding: 16px;
    text-align: center; border: 1px solid #333;
}
.metric-label { color: #aaa; font-size: 0.8rem; text-transform: uppercase; letter-spacing: 1px; }
.metric-value { color: #fff; font-size: 1.8rem; font-weight: 700; }

.section-header {
    font-size: 1.2rem; font-weight: 600;
    border-left: 4px solid #e74c3c;
    padding-left: 10px; margin: 16px 0 8px 0;
}
</style>
""", unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    if not os.path.exists(DATA_PATH):
        return None
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_models():
    """Load BN model and LR model."""
    # Bayesian Network
    from bayesian_model import build_bayesian_network, run_inference
    bn_model = build_bayesian_network()

    # Logistic Regression (load saved artifacts)
    import joblib
    lr_model  = joblib.load(os.path.join(BASE_DIR, "data", "lr_model.pkl"))
    lr_scaler = joblib.load(os.path.join(BASE_DIR, "data", "lr_scaler.pkl"))
    lr_le     = joblib.load(os.path.join(BASE_DIR, "data", "label_encoder.pkl"))

    return bn_model, lr_model, lr_scaler, lr_le


def get_risk_emoji(risk: str) -> str:
    return {"Low": "🟢", "Medium": "🟡", "High": "🔴"}.get(risk, "❓")


def bn_predict(bn_model, rainfall_d, temp_d, pop_d, prev_d, dr_d):
    """Run BN inference and return probability dict."""
    from bayesian_model import run_inference
    evidence = {
        "Rainfall":      rainfall_d,
        "Temperature":   temp_d,
        "PopDensity":    pop_d,
        "PreviousCases": prev_d,
        "DeathRate":     dr_d,
    }
    return run_inference(bn_model, evidence)


def lr_predict(lr_model, lr_scaler, lr_le, feature_dict):
    """Run LR prediction."""
    FEATURE_COLS = [
        "Cases", "Deaths", "DeathRate", "CaseGrowthRate",
        "MovingAvgCases", "Rainfall_mm", "Temperature_C",
        "Humidity_pct", "PopDensity", "CasesPer1000Density",
        "RegionCode", "PreviousCases"
    ]
    row = [feature_dict.get(c, 0) for c in FEATURE_COLS]
    X   = lr_scaler.transform([row])
    pred_enc  = lr_model.predict(X)[0]
    pred_prob = lr_model.predict_proba(X)[0]
    risk      = lr_le.inverse_transform([pred_enc])[0]
    prob_dict = dict(zip(lr_le.classes_, pred_prob))
    return risk, prob_dict


def prob_bar_chart(probs: dict, title: str):
    colors = {"Low": "#2ecc71", "Medium": "#f39c12", "High": "#e74c3c"}
    fig = go.Figure(go.Bar(
        x=list(probs.keys()),
        y=list(probs.values()),
        marker_color=[colors.get(k, "#888") for k in probs.keys()],
        text=[f"{v*100:.1f}%" for v in probs.values()],
        textposition="outside",
    ))
    fig.update_layout(
        title=title,
        yaxis=dict(range=[0, 1.1], tickformat=".0%"),
        plot_bgcolor="#1e1e2e",
        paper_bgcolor="#1e1e2e",
        font=dict(color="white"),
        height=320,
        margin=dict(t=50, b=30),
    )
    return fig


# ═════════════════════════════════════════════════════════════════════════════
#   MAIN APP
# ═════════════════════════════════════════════════════════════════════════════
def main():
    # ── Hero Header ──────────────────────────────────────────────────────────
    st.markdown('<p class="hero-title">🦟 Dengue Outbreak Risk Predictor</p>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Bayesian Network + Logistic Regression | India Dengue Dataset (2019–2024)</p>', unsafe_allow_html=True)
    st.divider()

    # ── Load data ─────────────────────────────────────────────────────────────
    df = load_data()
    if df is None:
        st.error("❌ Processed dataset not found. Please run `preprocessing.py` first.", icon="🚨")
        st.code("python preprocessing.py", language="bash")
        return

    # ── Check model files ─────────────────────────────────────────────────────
    model_ok = all(os.path.exists(os.path.join(BASE_DIR, "data", f))
                   for f in ["lr_model.pkl", "lr_scaler.pkl", "label_encoder.pkl"])

    if not model_ok:
        st.error("❌ ML model not found. Please run `ml_model.py` first.", icon="🚨")
        st.code("python ml_model.py", language="bash")
        return

    bn_model, lr_model, lr_scaler, lr_le = load_models()

    # ── Sidebar: Inputs ───────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("## ⚙️ Input Parameters")
        st.markdown("Adjust values to simulate a scenario:")

        states   = sorted(df["State"].unique())
        years    = sorted(df["Year"].unique())

        sel_state = st.selectbox("🗺️ State / UT", states, index=states.index("Kerala") if "Kerala" in states else 0)
        sel_year  = st.selectbox("📅 Year", years, index=len(years)-2)

        st.divider()
        st.markdown("**Disease Indicators**")
        cases_in  = st.number_input("Reported Cases",  min_value=0,   max_value=200000, value=5000, step=100)
        deaths_in = st.number_input("Reported Deaths", min_value=0,   max_value=5000,   value=10,   step=1)

        st.divider()
        st.markdown("**Environmental Conditions**")
        rain_opt = st.radio("🌧️ Rainfall Level",   ["Low", "Medium", "High"], index=1, horizontal=True)
        temp_opt = st.radio("🌡️ Temperature",      ["Cool", "Warm", "Hot"],  index=1, horizontal=True)

        rainfall_slider = st.slider("Rainfall (mm/yr)",  100, 4000, 1000, step=50)
        temp_slider     = st.slider("Temperature (°C)",  18,  40,   30)
        humidity_slider = st.slider("Humidity (%)",      30,  98,   70)

        st.divider()
        st.markdown("**Population & History**")
        pop_d_opt  = st.radio("Population Density", ["Low", "High"], index=1, horizontal=True)
        prev_d_opt = st.radio("Previous Year Cases", ["Low", "Medium", "High"], index=1, horizontal=True)
        dr_radio   = st.radio("Death Rate",          ["Low", "High"], index=0, horizontal=True)

        predict_btn = st.button("🔍 Run Prediction", type="primary", use_container_width=True)

    # ── Pull row from dataset for defaults ────────────────────────────────────
    row_match = df[(df["State"] == sel_state) & (df["Year"] == sel_year)]
    if not row_match.empty:
        row = row_match.iloc[0]
    else:
        row = df[df["State"] == sel_state].iloc[0]

    # ── Tabs ─────────────────────────────────────────────────────────────────
    tab1, tab2, tab3 = st.tabs(["🔮 Prediction", "📊 Data Explorer", "📈 Charts"])

    # ─────────────────────────────────────────────────────────────────────────
    with tab1:
        col_l, col_r = st.columns([1, 1], gap="large")

        # ── Selected State Info ───────────────────────────────────────────────
        with col_l:
            st.markdown(f'<div class="section-header">📋 Selected State Info</div>', unsafe_allow_html=True)
            if not row_match.empty:
                c1, c2, c3 = st.columns(3)
                c1.metric("Cases",    int(row.get("Cases", cases_in)))
                c2.metric("Deaths",   int(row.get("Deaths", deaths_in)))
                c3.metric("Region",   row.get("Region", "—"))
                c1.metric("Growth Rate", f"{row.get('CaseGrowthRate', 0):.1f}%")
                c2.metric("Death Rate",  f"{row.get('DeathRate', 0)*100:.2f}%")
                c3.metric("Actual Risk", row.get("RiskLevel", "—"))
            else:
                st.info("No historical data for this year.")

        # ── Run Prediction ────────────────────────────────────────────────────
        with col_r:
            st.markdown(f'<div class="section-header">🤖 Model Predictions</div>', unsafe_allow_html=True)

            if predict_btn or True:   # Always show on load
                # BN inference
                bn_probs = bn_predict(bn_model, rain_opt, temp_opt, pop_d_opt, prev_d_opt, dr_radio)
                bn_risk  = max(bn_probs, key=bn_probs.get)

                # LR inference
                dr_val = deaths_in / (cases_in + 1)
                prev_cases_val = float(row.get("PreviousCases", 0))
                pop_density_val = float(row.get("PopDensity", 500))
                region_code_val = float(row.get("RegionCode", 5))
                ma_cases_val    = float(row.get("MovingAvgCases", cases_in))
                cpik_val        = (cases_in / (pop_density_val + 1)) * 1000
                growth_val      = float(row.get("CaseGrowthRate", 0))

                feat = {
                    "Cases": cases_in, "Deaths": deaths_in,
                    "DeathRate": dr_val, "CaseGrowthRate": growth_val,
                    "MovingAvgCases": ma_cases_val,
                    "Rainfall_mm": rainfall_slider, "Temperature_C": temp_slider,
                    "Humidity_pct": humidity_slider,
                    "PopDensity": pop_density_val,
                    "CasesPer1000Density": cpik_val,
                    "RegionCode": region_code_val,
                    "PreviousCases": prev_cases_val,
                }
                lr_risk, lr_probs = lr_predict(lr_model, lr_scaler, lr_le, feat)

                # Display BN result
                st.markdown(f"**🧠 Bayesian Network**")
                st.markdown(
                    f'<div class="risk-card risk-{bn_risk}">{get_risk_emoji(bn_risk)} {bn_risk} Risk</div>',
                    unsafe_allow_html=True
                )
                # Display LR result
                st.markdown(f"**📐 Logistic Regression**")
                st.markdown(
                    f'<div class="risk-card risk-{lr_risk}">{get_risk_emoji(lr_risk)} {lr_risk} Risk</div>',
                    unsafe_allow_html=True
                )

        # ── Probability Charts ───────────────────────────────────────────────
        st.divider()
        st.markdown(f'<div class="section-header">📊 Outbreak Probability Distributions</div>', unsafe_allow_html=True)
        ch1, ch2 = st.columns(2)

        with ch1:
            fig_bn = prob_bar_chart(bn_probs, "Bayesian Network P(OutbreakRisk)")
            st.plotly_chart(fig_bn, use_container_width=True)

        with ch2:
            # Reorder LR probs to Low/Medium/High
            lr_probs_ordered = {k: lr_probs.get(k, 0) for k in ["Low", "Medium", "High"]}
            fig_lr = prob_bar_chart(lr_probs_ordered, "Logistic Regression P(RiskLevel)")
            st.plotly_chart(fig_lr, use_container_width=True)

        # ── Mathematical Explanation ─────────────────────────────────────────
        with st.expander("📐 Mathematical Basis — Bayes' Theorem"):
            st.markdown(r"""
### Bayesian Inference Formula

$$
P(OutbreakRisk = H \mid E) = \frac{P(E \mid OutbreakRisk=H) \cdot P(OutbreakRisk=H)}{P(E)}
$$

Where **E** = observed evidence (Rainfall, Temperature, PopDensity, PreviousCases, DeathRate)

The **joint probability** over the DAG is:

$$
P(X_1, X_2, \ldots, X_n) = \prod_{i=1}^{n} P(X_i \mid \text{Pa}(X_i))
$$

**Variable Elimination** marginalizes over hidden variables to compute the posterior:

$$
P(OutbreakRisk \mid E) \propto \sum_{\text{hidden}} \prod_{\text{factors}} \phi_i
$$

Each factor $\phi_i$ is a Conditional Probability Table (CPT) entry.
            """)

    # ─────────────────────────────────────────────────────────────────────────
    with tab2:
        st.markdown(f'<div class="section-header">📋 Processed Dataset Preview</div>', unsafe_allow_html=True)

        # Filters
        c1, c2, c3 = st.columns(3)
        filt_state = c1.multiselect("Filter by State", df["State"].unique(), default=[])
        filt_year  = c2.multiselect("Filter by Year",  df["Year"].unique(),  default=[])
        filt_risk  = c3.multiselect("Filter by Risk",  ["Low","Medium","High"], default=[])

        disp = df.copy()
        if filt_state: disp = disp[disp["State"].isin(filt_state)]
        if filt_year:  disp = disp[disp["Year"].isin(filt_year)]
        if filt_risk:  disp = disp[disp["RiskLevel"].isin(filt_risk)]

        st.dataframe(
            disp[["State","Year","Cases","Deaths","DeathRate","CaseGrowthRate",
                  "MovingAvgCases","Rainfall_mm","Temperature_C","Humidity_pct",
                  "PopDensity","Region","RiskLevel"]].round(4),
            use_container_width=True, height=400
        )
        st.caption(f"Showing {len(disp)} of {len(df)} records")

        st.divider()
        st.markdown(f'<div class="section-header">📊 Summary Statistics</div>', unsafe_allow_html=True)
        st.dataframe(df[["Cases","Deaths","CaseGrowthRate","Rainfall_mm","Temperature_C","PopDensity"]].describe().round(2),
                     use_container_width=True)

    # ─────────────────────────────────────────────────────────────────────────
    with tab3:
        st.markdown(f'<div class="section-header">📈 Analysis Charts</div>', unsafe_allow_html=True)

        chart_type = st.selectbox("Select Chart",
            ["Time Series (Top 10 States)", "Year-wise Totals", "Risk Distribution", "Correlation Heatmap"])

        if chart_type == "Time Series (Top 10 States)":
            totals = df.groupby("State")["Cases"].sum().nlargest(10).index
            sub    = df[df["State"].isin(totals)]
            fig    = px.line(sub.sort_values("Year"), x="Year", y="Cases", color="State",
                             markers=True, title="Dengue Cases (2019–2024) — Top 10 States",
                             template="plotly_dark")
            st.plotly_chart(fig, use_container_width=True)

        elif chart_type == "Year-wise Totals":
            yearly = df.groupby("Year")["Cases"].sum().reset_index()
            fig    = px.bar(yearly, x="Year", y="Cases", text="Cases",
                            title="India — Total Dengue Cases per Year",
                            color="Cases", color_continuous_scale="Reds",
                            template="plotly_dark")
            fig.update_traces(texttemplate="%{text:,.0f}", textposition="outside")
            st.plotly_chart(fig, use_container_width=True)

        elif chart_type == "Risk Distribution":
            counts = df["RiskLevel"].value_counts().reset_index()
            counts.columns = ["RiskLevel", "Count"]
            fig    = px.bar(counts, x="RiskLevel", y="Count", color="RiskLevel",
                            color_discrete_map={"Low":"#2ecc71","Medium":"#f39c12","High":"#e74c3c"},
                            title="Risk Level Distribution", template="plotly_dark")
            st.plotly_chart(fig, use_container_width=True)

        elif chart_type == "Correlation Heatmap":
            num_cols = ["Cases","Deaths","CaseGrowthRate","Rainfall_mm",
                        "Temperature_C","Humidity_pct","PopDensity","DeathRate"]
            corr = df[num_cols].corr().round(2)
            fig  = px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r",
                             zmin=-1, zmax=1, title="Feature Correlation Heatmap",
                             template="plotly_dark")
            st.plotly_chart(fig, use_container_width=True)

        # Show saved static outputs
        st.divider()
        st.markdown(f'<div class="section-header">🖼️ Saved Output Images</div>', unsafe_allow_html=True)
        img_files = [f for f in os.listdir(OUT_DIR) if f.endswith(".png")] if os.path.exists(OUT_DIR) else []
        if img_files:
            cols = st.columns(2)
            for i, img_file in enumerate(sorted(img_files)):
                with cols[i % 2]:
                    st.image(os.path.join(OUT_DIR, img_file),
                             caption=img_file.replace("_", " ").replace(".png", "").title(),
                             use_container_width=True)
        else:
            st.info("Run `visualizations.py` and both model scripts to generate output images.")

    # ── Footer ────────────────────────────────────────────────────────────────
    st.divider()
    st.markdown(
        "<center style='color:#555; font-size:0.8rem;'>"
        "Bayesian Disease Outbreak Risk Prediction · Course Project · "
        "Dengue Dataset India 2019–2024"
        "</center>",
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
