import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from utils import (
    load_data, PRIMARY, ACCENT, SECONDARY,
    INTENT_COLORS, FORMAT_COLORS, MOTIVATION_COLORS,
    AGE_ORDER, CITY_ORDER,
)
from eda import run_eda
from models import (
    train_classification, train_regression,
    train_clustering, association_mining,
    segment_profile,
    save_model, load_model, predict_new,
    COMP_COLS, INV_COLS,
)

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Reading Renaissance | Founder War Room",
    layout="wide",
    page_icon="📚",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Global CSS  (exact MoodCart design system, book-themed palette)
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&family=Space+Mono:wght@400;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Outfit', sans-serif !important;
}
.main-header {
    background: linear-gradient(135deg, #0d0d1a 0%, #1a0a2e 50%, #0d0d1a 100%);
    border-bottom: 2px solid #A855F733;
    padding: 28px 32px 20px;
    margin: -1rem -1rem 1.5rem;
}
.main-header h1 {
    font-size: 2.4rem; font-weight: 700;
    background: linear-gradient(90deg, #A855F7, #EC4899, #7C3AED);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin: 0; line-height: 1.2;
}
.main-header p {
    color: #b0a0c0; font-size: 1rem; margin: 6px 0 0;
}
.section-card {
    background: linear-gradient(135deg, #1a1a2e, #1a0a2e);
    border: 1px solid #A855F722;
    border-radius: 14px;
    padding: 20px 22px;
    margin-bottom: 16px;
}
.metric-card {
    background: linear-gradient(135deg, #1a1a2e, #2a1040);
    border: 1px solid #A855F744;
    border-radius: 12px;
    padding: 16px 14px;
    text-align: center;
}
.metric-card .value {
    font-size: 1.8rem; font-weight: 700; color: #A855F7;
}
.metric-card .label {
    font-size: 0.75rem; color: #b0a0c0; margin-top: 4px;
}
.metric-card .delta {
    font-size: 0.7rem; color: #4CAF50; margin-top: 3px;
}
.sidebar-logo {
    text-align: center; padding: 16px 0 8px;
}
.sidebar-logo .brand {
    font-size: 1.4rem; font-weight: 700;
    background: linear-gradient(90deg, #A855F7, #EC4899);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.nav-info {
    background: #1a0a2e; border-radius: 8px;
    padding: 10px 14px; margin: 8px 0;
    font-size: 0.8rem; color: #b0a0c0;
    border-left: 3px solid #A855F7;
}
.badge {
    display: inline-block;
    background: #A855F722; color: #A855F7;
    border: 1px solid #A855F755; border-radius: 20px;
    padding: 2px 10px; font-size: 0.72rem;
    margin: 2px;
}
.rule-card {
    background: #1a0a2e; border: 1px solid #A855F733;
    border-radius: 10px; padding: 12px 16px; margin-bottom: 8px;
}
.rule-card .arrow { color: #EC4899; font-size: 1.1rem; }
.rule-card .metrics { color: #b0a0c0; font-size: 0.78rem; margin-top: 4px; }
.stButton > button {
    background: linear-gradient(135deg, #7C3AED, #A855F7) !important;
    color: white !important; border: none !important;
    border-radius: 8px !important; font-weight: 600 !important;
    padding: 0.5rem 1.5rem !important;
    transition: all 0.2s ease !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #A855F7, #EC4899) !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 20px #A855F755 !important;
}
div[data-testid="stDataFrame"] {
    border: 1px solid #A855F722; border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

CHART_BG   = "rgba(0,0,0,0)"
FONT_COLOR = "#e8e0f0"
GRID_COLOR = "rgba(168,85,247,0.12)"


def _layout(fig, title="", height=420):
    fig.update_layout(
        title=title,
        height=height,
        plot_bgcolor=CHART_BG,
        paper_bgcolor=CHART_BG,
        font=dict(color=FONT_COLOR, size=12),
        title_font=dict(size=15, color=PRIMARY),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=30, r=20, t=50, b=30),
        xaxis=dict(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
        yaxis=dict(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
    )
    return fig


def _kpi(col, label, value, delta=None):
    col.markdown(f"""
    <div class="metric-card">
        <div class="value">{value}</div>
        <div class="label">{label}</div>
        {"<div class='delta'>"+delta+"</div>" if delta else ""}
    </div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Session state init
# ─────────────────────────────────────────────────────────────────────────────
for key in ["df", "clf_results", "reg_scores", "cluster_labels", "pca_df", "inertias"]:
    if key not in st.session_state:
        st.session_state[key] = None

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div class="sidebar-logo">
        <div class="brand">📚 Reading Renaissance</div>
        <div style="font-size:0.72rem;color:#b0a0c0;">Founder War Room Dashboard</div>
    </div>""", unsafe_allow_html=True)
    st.markdown("---")

    menu = st.radio(
        "Navigation",
        ["🏠 Home", "📂 Upload Data", "📊 EDA",
         "🤖 Classification", "📈 Regression",
         "🔵 Clustering", "🔗 Association Rules",
         "👥 Segment Profiler", "🔮 Predict New"],
        label_visibility="collapsed",
    )

    st.markdown("---")
    if st.session_state["df"] is not None:
        df_info = st.session_state["df"]
        st.markdown(f"""<div class="nav-info">
            ✅ Dataset loaded<br>
            <b>{len(df_info):,}</b> rows · <b>{df_info.shape[1]}</b> cols
        </div>""", unsafe_allow_html=True)

        if "Final_Intent" in df_info.columns:
            yes_pct = (df_info["Final_Intent"] == "Yes").mean() * 100
            st.markdown(f"""<div class="nav-info">
                🎯 Purchase Intent<br>
                Yes: <b>{yes_pct:.1f}%</b>
            </div>""", unsafe_allow_html=True)
    else:
        st.markdown("""<div class="nav-info">⚠️ No data loaded yet.<br>Go to Upload Data first.</div>""",
                    unsafe_allow_html=True)

    st.markdown("---")
    st.caption("Reading Renaissance · v2.0")

# ─────────────────────────────────────────────────────────────────────────────
# HOME
# ─────────────────────────────────────────────────────────────────────────────
if menu == "🏠 Home":
    st.markdown("""
    <div class="main-header">
        <h1>📚 Reading Renaissance — Founder War Room</h1>
        <p>Understand how reading habits, aesthetics & lifestyle drive consumer purchase intent</p>
    </div>""", unsafe_allow_html=True)

    st.markdown("### What this dashboard covers")
    col1, col2, col3 = st.columns(3)
    features = [
        ("📊", "Exploratory Analysis", "7-tab deep dive — demographics, formats, habits, spend, intent"),
        ("🤖", "Classification ML", "Predict purchase intent with 5 models + feature importance"),
        ("📈", "Regression ML", "Predict lifestyle spend — Linear, RF & Gradient Boosting"),
        ("🔵", "Clustering", "KMeans segmentation with PCA scatter + elbow curve"),
        ("🔗", "Association Rules", "Apriori companion & inventory bundle mining with lift"),
        ("👥", "Segment Profiler", "Slice any demographic dimension vs spend & intent"),
        ("🔮", "Predict New", "Upload new CSV → instant predictions with probability scores"),
        ("💾", "Model Export", "Save & reload trained models via joblib"),
        ("📦", "Product Bundles", "Identify high-lift cross-sell combos from reading data"),
    ]
    cols = [col1, col2, col3]
    for i, (icon, title, desc) in enumerate(features):
        cols[i % 3].markdown(f"""
        <div class="section-card">
            <div style="font-size:1.6rem;">{icon}</div>
            <div style="font-weight:600;color:{PRIMARY};margin:6px 0 4px;">{title}</div>
            <div style="font-size:0.82rem;color:#b0a0c0;">{desc}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.info("👈 Use the sidebar to navigate. Start with **📂 Upload Data** if you haven't already.")

# ─────────────────────────────────────────────────────────────────────────────
# UPLOAD DATA
# ─────────────────────────────────────────────────────────────────────────────
elif menu == "📂 Upload Data":
    st.markdown(f'<h2 style="color:{PRIMARY};">📂 Upload Dataset</h2>', unsafe_allow_html=True)
    f = st.file_uploader("Upload Reading Renaissance CSV file", type=["csv"])
    if f:
        st.session_state["df"] = load_data(f)
        df = st.session_state["df"]
        st.success(f"✅ Data loaded — {len(df):,} rows · {df.shape[1]} columns")

        c1, c2, c3, c4 = st.columns(4)
        _kpi(c1, "Total Respondents", f"{len(df):,}")
        _kpi(c2, "Columns", f"{df.shape[1]}")
        avg_hrs = pd.to_numeric(df.get("Monthly_Reading_Hours"), errors="coerce").mean()
        _kpi(c3, "Avg Reading Hrs/Month", f"{avg_hrs:.1f} hrs" if pd.notna(avg_hrs) else "—")
        if "Final_Intent" in df.columns:
            yes_pct = (df["Final_Intent"] == "Yes").mean() * 100
            _kpi(c4, "Purchase Intent (Yes)", f"{yes_pct:.1f}%")

        st.markdown("---")
        st.subheader("Data Preview")
        st.dataframe(df.head(15), use_container_width=True)

        st.subheader("Column Summary")
        summary = pd.DataFrame({
            "dtype":    df.dtypes,
            "non_null": df.notna().sum(),
            "nulls":    df.isna().sum(),
            "unique":   df.nunique(),
        }).reset_index().rename(columns={"index": "Column"})
        st.dataframe(summary, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# EDA
# ─────────────────────────────────────────────────────────────────────────────
elif menu == "📊 EDA":
    if st.session_state["df"] is not None:
        run_eda(st.session_state["df"])
    else:
        st.warning("⚠️ Please upload data first.")

# ─────────────────────────────────────────────────────────────────────────────
# CLASSIFICATION
# ─────────────────────────────────────────────────────────────────────────────
elif menu == "🤖 Classification":
    st.markdown(f'<h2 style="color:{PRIMARY};">🤖 Classification — Predict Purchase Intent</h2>',
                unsafe_allow_html=True)
    st.markdown("Trains 5 models to classify whether a reader is **Yes / No / Maybe** likely to purchase.")

    if st.session_state["df"] is None:
        st.warning("⚠️ Please upload data first.")
    else:
        if st.button("▶ Train All Classification Models", type="primary"):
            with st.spinner("Training 5 models… ~30-60 seconds"):
                try:
                    res, best_model, le, cols, conf_mats, best_name, feat_imp = \
                        train_classification(st.session_state["df"])
                    save_model(best_model, le, cols)
                    st.session_state["clf_results"]   = res
                    st.session_state["clf_conf_mats"] = conf_mats
                    st.session_state["clf_best_name"] = best_name
                    st.session_state["clf_feat_imp"]  = feat_imp
                    st.session_state["clf_le"]        = le
                    st.success(f"✅ Training complete! Best model: **{best_name}** · F1: {res['F1 Score'].max():.4f}")
                except Exception as e:
                    st.error(f"Training error: {e}")

        if st.session_state.get("clf_results") is not None:
            res       = st.session_state["clf_results"]
            conf_mats = st.session_state.get("clf_conf_mats", {})
            best_name = st.session_state.get("clf_best_name", "")
            feat_imp  = st.session_state.get("clf_feat_imp")
            le        = st.session_state.get("clf_le")

            st.subheader("📊 Model Comparison")
            styled = res.style.highlight_max(
                subset=["Accuracy", "Precision", "Recall", "F1 Score"],
                color="#2a0a4e"
            ).format({
                "Accuracy": "{:.4f}", "Precision": "{:.4f}",
                "Recall": "{:.4f}", "F1 Score": "{:.4f}",
            })
            st.dataframe(styled, use_container_width=True)

            col1, col2 = st.columns(2)
            with col1:
                fig = px.bar(res, x="Model", y="F1 Score",
                             color="Model", text=res["F1 Score"].round(4),
                             color_discrete_sequence=[PRIMARY, SECONDARY, ACCENT, "#FF9800", "#4CAF50"])
                fig.update_traces(textposition="outside")
                st.plotly_chart(_layout(fig, "F1 Score by Model"), use_container_width=True)

            with col2:
                fig2 = go.Figure()
                metrics = ["Accuracy", "Precision", "Recall", "F1 Score"]
                colors  = [PRIMARY, SECONDARY, ACCENT, "#FF9800", "#4CAF50"]
                for i, row in res.iterrows():
                    fig2.add_trace(go.Scatterpolar(
                        r=[row[m] for m in metrics],
                        theta=metrics, fill="toself",
                        name=row["Model"],
                        line_color=colors[i % len(colors)],
                    ))
                fig2.update_layout(
                    polar=dict(radialaxis=dict(range=[0, 1], color=FONT_COLOR, gridcolor=GRID_COLOR)),
                    paper_bgcolor=CHART_BG, plot_bgcolor=CHART_BG,
                    font=dict(color=FONT_COLOR),
                    title=dict(text="Model Radar Comparison", font=dict(color=PRIMARY, size=15)),
                    height=420,
                )
                st.plotly_chart(fig2, use_container_width=True)

            if feat_imp is not None:
                st.subheader(f"🔍 Top 20 Feature Importances ({best_name})")
                fig3 = px.bar(feat_imp.sort_values("Importance"),
                              x="Importance", y="Feature",
                              orientation="h", color="Importance",
                              color_continuous_scale=["#2a1a3e", PRIMARY, ACCENT])
                st.plotly_chart(_layout(fig3, "", 520), use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# REGRESSION
# ─────────────────────────────────────────────────────────────────────────────
elif menu == "📈 Regression":
    st.markdown(f'<h2 style="color:{PRIMARY};">📈 Regression — Predict Lifestyle Spend</h2>',
                unsafe_allow_html=True)
    st.markdown("Predict a reader's **Monthly Lifestyle Spend** using Linear Regression, Random Forest & Gradient Boosting.")

    if st.session_state["df"] is None:
        st.warning("⚠️ Please upload data first.")
    else:
        if st.button("▶ Train Regression Models", type="primary"):
            with st.spinner("Training models…"):
                try:
                    scores, best_model, feat_imp, avp = train_regression(st.session_state["df"])
                    st.session_state["reg_scores"]   = scores
                    st.session_state["reg_feat_imp"] = feat_imp
                    st.session_state["reg_avp"]      = avp
                    best_name = max(scores, key=lambda k: scores[k]["R²"])
                    st.success(f"✅ Done! Best model: **{best_name}** · R² = {scores[best_name]['R²']:.4f}")
                except Exception as e:
                    st.error(f"Training error: {e}")

        if st.session_state.get("reg_scores") is not None:
            scores   = st.session_state["reg_scores"]
            feat_imp = st.session_state.get("reg_feat_imp")
            avp      = st.session_state.get("reg_avp")

            st.subheader("📊 Regression Model Performance")
            scores_df = pd.DataFrame([
                {"Model": k, "R² Score": v["R²"], "MAE (₹)": v["MAE (₹)"]}
                for k, v in scores.items()
            ])
            st.dataframe(scores_df.style.highlight_max(subset=["R² Score"], color="#2a0a4e"),
                         use_container_width=True)

            col1, col2 = st.columns(2)
            with col1:
                fig = px.bar(scores_df, x="Model", y="R² Score",
                             color="Model", text="R² Score",
                             color_discrete_sequence=[PRIMARY, ACCENT, "#FF9800"])
                fig.update_traces(texttemplate="%{text:.4f}", textposition="outside")
                st.plotly_chart(_layout(fig, "R² Score Comparison"), use_container_width=True)

            with col2:
                fig2 = px.bar(scores_df, x="Model", y="MAE (₹)",
                              color="Model", text="MAE (₹)",
                              color_discrete_sequence=[PRIMARY, ACCENT, "#FF9800"])
                fig2.update_traces(texttemplate="₹%{text:,.0f}", textposition="outside")
                st.plotly_chart(_layout(fig2, "Mean Absolute Error (lower = better)"), use_container_width=True)

            if avp is not None:
                st.subheader("📉 Actual vs Predicted Spend")
                fig3 = px.scatter(avp, x="Actual", y="Predicted",
                                  color_discrete_sequence=[PRIMARY], opacity=0.6)
                max_val = max(avp["Actual"].max(), avp["Predicted"].max())
                fig3.add_shape(type="line", x0=0, y0=0, x1=max_val, y1=max_val,
                               line=dict(color=ACCENT, dash="dash"))
                fig3.update_layout(xaxis_title="Actual Spend (₹)", yaxis_title="Predicted Spend (₹)")
                st.plotly_chart(_layout(fig3, "Actual vs Predicted (Best Model, Sample 300)", 420),
                                use_container_width=True)

            if feat_imp is not None:
                st.subheader("🔍 Feature Importances — Spend Predictor")
                fig4 = px.bar(feat_imp.sort_values("Importance"),
                              x="Importance", y="Feature",
                              orientation="h", color="Importance",
                              color_continuous_scale=["#2a1a3e", PRIMARY, ACCENT])
                st.plotly_chart(_layout(fig4, "", 500), use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# CLUSTERING
# ─────────────────────────────────────────────────────────────────────────────
elif menu == "🔵 Clustering":
    st.markdown(f'<h2 style="color:{PRIMARY};">🔵 KMeans Clustering — Reader Segments</h2>',
                unsafe_allow_html=True)

    if st.session_state["df"] is None:
        st.warning("⚠️ Please upload data first.")
    else:
        col_k, col_btn = st.columns([1, 3])
        k = col_k.slider("Number of clusters (k)", 2, 8, 4)

        if st.button("▶ Run Clustering", type="primary"):
            with st.spinner("Running KMeans + PCA…"):
                try:
                    labels, pca_df, inertias = train_clustering(st.session_state["df"], k=k)
                    st.session_state["cluster_labels"] = labels
                    st.session_state["pca_df"]         = pca_df
                    st.session_state["inertias"]       = inertias
                    st.success(f"✅ Clustering complete — {k} clusters found.")
                except Exception as e:
                    st.error(f"Clustering error: {e}")

        if st.session_state.get("pca_df") is not None:
            labels   = st.session_state["cluster_labels"]
            pca_df   = st.session_state["pca_df"]
            inertias = st.session_state["inertias"]

            col1, col2 = st.columns(2)
            with col1:
                fig = px.scatter(pca_df, x="PC1", y="PC2",
                                 color="Cluster",
                                 color_discrete_sequence=[PRIMARY, ACCENT, "#FF9800", "#4CAF50",
                                                          "#26C6DA", "#5C6BC0", "#B71C1C", "#FF5722"],
                                 opacity=0.75)
                st.plotly_chart(_layout(fig, "PCA 2D Cluster Scatter", 440), use_container_width=True)

            with col2:
                counts = pd.Series(labels).value_counts().sort_index()
                counts.index = [f"Cluster {i}" for i in counts.index]
                fig2 = px.bar(
                    x=counts.index, y=counts.values,
                    color=counts.index,
                    text=counts.values,
                    color_discrete_sequence=[PRIMARY, ACCENT, "#FF9800", "#4CAF50",
                                             "#26C6DA", "#5C6BC0", "#B71C1C", "#FF5722"],
                )
                fig2.update_traces(textposition="outside")
                st.plotly_chart(_layout(fig2, "Cluster Sizes", 440), use_container_width=True)

            st.subheader("📐 Elbow Curve (Inertia vs k)")
            elbow_df = pd.DataFrame({"k": range(2, 10), "Inertia": inertias})
            fig3 = px.line(elbow_df, x="k", y="Inertia",
                           markers=True, color_discrete_sequence=[PRIMARY])
            fig3.update_traces(marker=dict(color=ACCENT, size=8))
            st.plotly_chart(_layout(fig3, "Elbow Curve — Choose Optimal k", 360), use_container_width=True)

            df_tmp = st.session_state["df"].copy()
            df_tmp["Cluster"] = [f"Cluster {l}" for l in labels]

            st.subheader("📋 Cluster Profile Summary")
            profile = segment_profile(df_tmp, "Cluster")
            st.dataframe(profile, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# ASSOCIATION RULES
# ─────────────────────────────────────────────────────────────────────────────
elif menu == "🔗 Association Rules":
    st.markdown(f'<h2 style="color:{PRIMARY};">🔗 Association Rules — Product Bundle Mining</h2>',
                unsafe_allow_html=True)
    st.markdown("Uses **Apriori** to find frequently paired companion & inventory items and high-lift bundle rules.")

    if st.session_state["df"] is None:
        st.warning("⚠️ Please upload data first.")
    else:
        tab1, tab2 = st.tabs(["☕ Companion Items", "📦 Inventory Items"])

        with tab1:
            col1, col2, col3 = st.columns(3)
            min_sup_c  = col1.slider("Min Support",    0.01, 0.50, 0.10, 0.01, key="cs")
            min_conf_c = col2.slider("Min Confidence", 0.10, 0.90, 0.30, 0.05, key="cc")
            top_n_c    = col3.slider("Show Top N Rules", 10, 100, 30, 10, key="cn")

            if st.button("▶ Mine Companion Rules", type="primary", key="mine_comp"):
                with st.spinner("Running Apriori on companion items…"):
                    try:
                        rules = association_mining(
                            st.session_state["df"],
                            columns=COMP_COLS,
                            min_support=min_sup_c,
                        )
                        if not rules.empty:
                            rules = rules[rules["confidence"] >= min_conf_c]
                        st.session_state["comp_rules"] = rules
                        if rules.empty:
                            st.warning("No rules found — try lowering thresholds.")
                        else:
                            st.success(f"✅ Found **{len(rules)}** association rules.")
                    except Exception as e:
                        st.error(f"Association mining error: {e}")

            if st.session_state.get("comp_rules") is not None:
                rules = st.session_state["comp_rules"]
                if not rules.empty:
                    c1, c2, c3 = st.columns(3)
                    _kpi(c1, "Total Rules",    f"{len(rules):,}")
                    _kpi(c2, "Avg Confidence", f"{rules['confidence'].mean():.2f}")
                    _kpi(c3, "Max Lift",       f"{rules['lift'].max():.2f}")
                    st.markdown("---")

                    col_a, col_b = st.columns(2)
                    with col_a:
                        top_rules = rules.head(top_n_c)
                        fig = px.scatter(top_rules, x="support", y="confidence",
                                         size="lift", color="lift",
                                         color_continuous_scale=["#2a1a3e", PRIMARY, ACCENT],
                                         hover_data=["antecedents", "consequents"],
                                         labels={"support": "Support", "confidence": "Confidence"})
                        st.plotly_chart(_layout(fig, "Support vs Confidence (bubble = Lift)", 400),
                                        use_container_width=True)

                    with col_b:
                        lift_df = rules.head(20).copy()
                        lift_df["rule"] = lift_df["antecedents"] + " → " + lift_df["consequents"]
                        lift_df = lift_df.sort_values("lift")
                        fig2 = px.bar(lift_df, x="lift", y="rule",
                                      orientation="h", color="lift",
                                      color_continuous_scale=["#2a1a3e", PRIMARY, ACCENT])
                        st.plotly_chart(_layout(fig2, "Top Rules by Lift", 480), use_container_width=True)

                    st.subheader(f"📋 Top {min(top_n_c, len(rules))} Companion Rules")
                    disp = rules.head(top_n_c).copy()
                    disp["support"]    = disp["support"].round(3)
                    disp["confidence"] = disp["confidence"].round(3)
                    disp["lift"]       = disp["lift"].round(2)
                    st.dataframe(
                        disp.style.background_gradient(subset=["lift", "confidence"], cmap="Purples"),
                        use_container_width=True,
                    )

        with tab2:
            col1, col2, col3 = st.columns(3)
            min_sup_i  = col1.slider("Min Support",    0.01, 0.50, 0.10, 0.01, key="is")
            min_conf_i = col2.slider("Min Confidence", 0.10, 0.90, 0.30, 0.05, key="ic")
            top_n_i    = col3.slider("Show Top N Rules", 10, 100, 30, 10, key="in")

            if st.button("▶ Mine Inventory Rules", type="primary", key="mine_inv"):
                with st.spinner("Running Apriori on inventory items…"):
                    try:
                        rules2 = association_mining(
                            st.session_state["df"],
                            columns=INV_COLS,
                            min_support=min_sup_i,
                        )
                        if not rules2.empty:
                            rules2 = rules2[rules2["confidence"] >= min_conf_i]
                        st.session_state["inv_rules"] = rules2
                        if rules2.empty:
                            st.warning("No rules found — try lowering thresholds.")
                        else:
                            st.success(f"✅ Found **{len(rules2)}** association rules.")
                    except Exception as e:
                        st.error(f"Association mining error: {e}")

            if st.session_state.get("inv_rules") is not None:
                rules2 = st.session_state["inv_rules"]
                if not rules2.empty:
                    c1, c2, c3 = st.columns(3)
                    _kpi(c1, "Total Rules",    f"{len(rules2):,}")
                    _kpi(c2, "Avg Confidence", f"{rules2['confidence'].mean():.2f}")
                    _kpi(c3, "Max Lift",       f"{rules2['lift'].max():.2f}")
                    st.markdown("---")

                    col_a, col_b = st.columns(2)
                    with col_a:
                        top_rules2 = rules2.head(top_n_i)
                        fig = px.scatter(top_rules2, x="support", y="confidence",
                                         size="lift", color="lift",
                                         color_continuous_scale=["#2a1a3e", PRIMARY, ACCENT],
                                         hover_data=["antecedents", "consequents"])
                        st.plotly_chart(_layout(fig, "Support vs Confidence (bubble = Lift)", 400),
                                        use_container_width=True)

                    with col_b:
                        lift_df2 = rules2.head(20).copy()
                        lift_df2["rule"] = lift_df2["antecedents"] + " → " + lift_df2["consequents"]
                        lift_df2 = lift_df2.sort_values("lift")
                        fig2 = px.bar(lift_df2, x="lift", y="rule",
                                      orientation="h", color="lift",
                                      color_continuous_scale=["#2a1a3e", PRIMARY, ACCENT])
                        st.plotly_chart(_layout(fig2, "Top Rules by Lift", 480), use_container_width=True)

                    st.subheader(f"📋 Top {min(top_n_i, len(rules2))} Inventory Rules")
                    disp2 = rules2.head(top_n_i).copy()
                    disp2["support"]    = disp2["support"].round(3)
                    disp2["confidence"] = disp2["confidence"].round(3)
                    disp2["lift"]       = disp2["lift"].round(2)
                    st.dataframe(
                        disp2.style.background_gradient(subset=["lift", "confidence"], cmap="Purples"),
                        use_container_width=True,
                    )

# ─────────────────────────────────────────────────────────────────────────────
# SEGMENT PROFILER
# ─────────────────────────────────────────────────────────────────────────────
elif menu == "👥 Segment Profiler":
    st.markdown(f'<h2 style="color:{PRIMARY};">👥 Segment Profiler</h2>', unsafe_allow_html=True)
    st.markdown("Slice any demographic dimension and compare spend, intent rate and size.")

    if st.session_state["df"] is None:
        st.warning("⚠️ Please upload data first.")
    else:
        df = st.session_state["df"]
        cat_cols = [c for c in df.select_dtypes("object").columns
                    if df[c].nunique() <= 12 and c not in
                    ["Final_Intent", "Respondent_ID",
                     "Primary_Format", "Reading_Motivation",
                     "Annotation_Style", "Gifting_Frequency"]]

        seg_col = st.selectbox("Select segmentation dimension", cat_cols)

        if seg_col:
            profile = segment_profile(df, seg_col)
            df_s = df.copy()
            df_s["Monthly_Lifestyle_Spend"] = pd.to_numeric(df_s["Monthly_Lifestyle_Spend"], errors="coerce")

            c1, c2, c3 = st.columns(3)
            _kpi(c1, "Segments", f"{len(profile)}")
            _kpi(c2, "Total Respondents", f"{profile['Count'].sum():,}")
            if "Intent_Yes_%" in profile.columns:
                _kpi(c3, "Best Intent Rate",
                     f"{profile['Intent_Yes_%'].max():.1f}%",
                     profile.loc[profile['Intent_Yes_%'].idxmax(), seg_col])

            st.markdown("---")
            st.dataframe(profile, use_container_width=True)

            col1, col2 = st.columns(2)
            with col1:
                fig = px.bar(profile, x=seg_col, y="Avg_Spend",
                             color=seg_col, text="Avg_Spend",
                             color_discrete_sequence=px.colors.qualitative.Bold)
                fig.update_traces(texttemplate="₹%{text:,.0f}", textposition="outside")
                st.plotly_chart(_layout(fig, f"Avg Spend by {seg_col}"), use_container_width=True)

            with col2:
                if "Intent_Yes_%" in profile.columns:
                    fig2 = px.bar(profile, x=seg_col, y="Intent_Yes_%",
                                  color=seg_col, text="Intent_Yes_%",
                                  color_discrete_sequence=px.colors.qualitative.Set2)
                    fig2.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
                    st.plotly_chart(_layout(fig2, f"Purchase Intent Yes% by {seg_col}"),
                                    use_container_width=True)

            col3, col4 = st.columns(2)
            with col3:
                fig3 = px.pie(profile, names=seg_col, values="Count",
                              hole=0.45, color_discrete_sequence=px.colors.qualitative.Pastel)
                st.plotly_chart(_layout(fig3, f"Respondent Share by {seg_col}"), use_container_width=True)

            with col4:
                fig4 = px.box(df_s, x=seg_col, y="Monthly_Lifestyle_Spend",
                              color=seg_col,
                              color_discrete_sequence=px.colors.qualitative.Bold)
                st.plotly_chart(_layout(fig4, f"Spend Distribution by {seg_col}"), use_container_width=True)

            if "Primary_Format" in df.columns:
                st.subheader(f"📚 Reading Format Breakdown by {seg_col}")
                ct = pd.crosstab(df[seg_col], df["Primary_Format"])
                ct_pct = ct.div(ct.sum(axis=1), axis=0) * 100
                melted5 = ct_pct.reset_index().melt(id_vars=seg_col)
                melted5 = melted5.rename(columns={"variable": "Format", "value": "%"})
                melted5["label"] = melted5["%"].round(0).astype(int).astype(str) + "%"
                fig5 = px.bar(melted5,
                              x=seg_col, y="%", color="Format",
                              barmode="stack", text="label",
                              color_discrete_map=FORMAT_COLORS)
                st.plotly_chart(_layout(fig5, f"Format % by {seg_col}", 440), use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# PREDICT NEW
# ─────────────────────────────────────────────────────────────────────────────
elif menu == "🔮 Predict New":
    st.markdown(f'<h2 style="color:{PRIMARY};">🔮 Predict on New Data</h2>', unsafe_allow_html=True)
    st.markdown("Upload a CSV with the same columns (minus `Final_Intent`) to get purchase intent predictions.")

    f = st.file_uploader("Upload new CSV (same structure, no target column)", type=["csv"])
    if f:
        try:
            df_new = pd.read_csv(f)
            model, le, cols = load_model()
            preds, proba, classes = predict_new(df_new, model, le, cols)
            df_new["Prediction"] = preds

            if proba is not None:
                for i, cls in enumerate(classes):
                    df_new[f"Prob_{cls}"] = proba[:, i].round(3)

            st.success(f"✅ Predicted **{len(df_new):,}** rows.")

            pred_counts = pd.Series(preds).value_counts().reset_index()
            pred_counts.columns = ["Prediction", "Count"]
            pred_counts["Pct"] = (pred_counts["Count"] / len(preds) * 100).round(1)

            c1, c2, c3 = st.columns(3)
            for idx, row in pred_counts.iterrows():
                col_w = [c1, c2, c3][idx % 3]
                _kpi(col_w, row["Prediction"], f"{row['Count']:,}", f"{row['Pct']:.1f}%")

            col_a, col_b = st.columns(2)
            with col_a:
                fig = px.bar(pred_counts, x="Prediction", y="Count",
                             color="Prediction", text=pred_counts["Pct"].astype(str) + "%",
                             color_discrete_map=INTENT_COLORS)
                fig.update_traces(textposition="outside")
                st.plotly_chart(_layout(fig, "Prediction Distribution"), use_container_width=True)
            with col_b:
                fig2 = px.pie(pred_counts, names="Prediction", values="Count",
                              hole=0.45, color="Prediction",
                              color_discrete_map=INTENT_COLORS)
                st.plotly_chart(_layout(fig2, "Prediction Share"), use_container_width=True)

            st.subheader("📋 Prediction Results")
            disp_cols = ["Prediction"] + [f"Prob_{c}" for c in classes if f"Prob_{c}" in df_new.columns]
            disp_cols += [c for c in df_new.columns if c not in disp_cols]
            st.dataframe(df_new[disp_cols].head(50), use_container_width=True)

            csv_out = df_new.to_csv(index=False).encode("utf-8")
            st.download_button("⬇️ Download Full Predictions CSV",
                               csv_out, "reading_renaissance_predictions.csv", "text/csv")

        except FileNotFoundError:
            st.error("❌ No trained model found. Please run **Classification** first.")
        except Exception as e:
            st.error(f"Prediction error: {e}")

# ─────────────────────────────────────────────────────────────────────────────
st.sidebar.markdown("---")
st.sidebar.caption("Reading Renaissance Analytics · Streamlit · v2.0")
