import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from utils import (
    INTENT_COLORS, FORMAT_COLORS, MOTIVATION_COLORS,
    PRIMARY, SECONDARY, ACCENT,
    AGE_ORDER, CITY_ORDER, FORMAT_ORDER, ATTENTION_ORDER,
    build_segment_profile,
)

# ─── palette helpers ─────────────────────────────────────────────────────────
PASTEL  = px.colors.qualitative.Pastel
BOLD    = px.colors.qualitative.Bold
SET2    = px.colors.qualitative.Set2
PLOTLY  = px.colors.qualitative.Plotly

CHART_BG   = "rgba(0,0,0,0)"
PAPER_BG   = "rgba(0,0,0,0)"
FONT_COLOR = "#e8e0f0"
GRID_COLOR = "rgba(168,85,247,0.12)"


def _layout(fig, title="", height=420):
    fig.update_layout(
        title=title,
        height=height,
        plot_bgcolor=CHART_BG,
        paper_bgcolor=PAPER_BG,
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
    <div style="background:linear-gradient(135deg,#1a1a2e,#2a1a3e);
                border:1px solid {PRIMARY}33; border-radius:12px;
                padding:18px 16px; text-align:center; margin-bottom:8px;">
        <div style="font-size:24px; font-weight:700; color:{PRIMARY};">{value}</div>
        <div style="font-size:12px; color:#b0a0c0; margin-top:4px;">{label}</div>
        {"<div style='font-size:11px;color:#4CAF50;margin-top:2px;'>"+delta+"</div>" if delta else ""}
    </div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
def run_eda(df: pd.DataFrame):
    st.markdown(f"""
    <h2 style="color:{PRIMARY};margin-bottom:4px;">📊 Exploratory Data Analysis</h2>
    <p style="color:#b0a0c0;margin-top:0;">Deep-dive into Reading Renaissance survey responses — demographics,
    reading habits, formats, companion products, spend & purchase intent.</p>
    """, unsafe_allow_html=True)

    tabs = st.tabs([
        "🔍 Overview", "👥 Demographics", "📖 Reading Habits",
        "🎨 Preferences & Lifestyle", "💰 Spend Analysis", "📦 Products & Inventory",
        "🎯 Purchase Intent",
    ])

    # ── 0 OVERVIEW ────────────────────────────────────────────────────────────
    with tabs[0]:
        st.subheader("Dataset Snapshot")
        df_num = df.copy()
        df_num["Monthly_Lifestyle_Spend"] = pd.to_numeric(df_num["Monthly_Lifestyle_Spend"], errors="coerce")
        df_num["Monthly_Reading_Hours"]   = pd.to_numeric(df_num["Monthly_Reading_Hours"],   errors="coerce")

        c1, c2, c3, c4, c5 = st.columns(5)
        _kpi(c1, "Total Respondents",    f"{len(df):,}")
        _kpi(c2, "Columns",              f"{df.shape[1]}")
        _kpi(c3, "Avg Reading Hrs/Month", f"{df_num['Monthly_Reading_Hours'].mean():.1f} hrs")
        _kpi(c4, "Avg Lifestyle Spend",  f"₹{df_num['Monthly_Lifestyle_Spend'].mean():,.0f}")
        if "Final_Intent" in df.columns:
            yes_pct = (df["Final_Intent"] == "Yes").mean() * 100
            _kpi(c5, "Purchase Intent (Yes)", f"{yes_pct:.1f}%",
                 f"{(df['Final_Intent']=='Yes').sum():,} respondents")
        else:
            _kpi(c5, "Unique Age Groups", f"{df['Age_Group'].nunique()}" if "Age_Group" in df.columns else "—")

        st.markdown("---")
        st.subheader("📋 Raw Data Preview")
        st.dataframe(df.head(10), use_container_width=True)

        if "Final_Intent" in df.columns:
            st.subheader("🎯 Purchase Intent Distribution")
            counts = df["Final_Intent"].value_counts().reset_index()
            counts.columns = ["Intent", "Count"]
            counts["Intent"] = counts["Intent"].astype(str)
            counts["Pct"] = (counts["Count"] / counts["Count"].sum() * 100).round(1)
            present_int = counts["Intent"].unique().tolist()
            cmap_ov = {k: v for k, v in INTENT_COLORS.items() if k in present_int}

            col_a, col_b = st.columns(2)
            with col_a:
                fig = px.bar(counts, x="Intent", y="Count",
                             color="Intent", text=counts["Pct"].astype(str) + "%",
                             color_discrete_map=cmap_ov if cmap_ov else None)
                fig.update_traces(textposition="outside")
                st.plotly_chart(_layout(fig, "Intent Distribution"), use_container_width=True)
            with col_b:
                fig2 = px.pie(counts, names="Intent", values="Count",
                              hole=0.5, color="Intent",
                              color_discrete_map=cmap_ov if cmap_ov else None)
                fig2.update_traces(textinfo="percent+label")
                st.plotly_chart(_layout(fig2, "Intent Share"), use_container_width=True)

        st.subheader("🔎 Missing Values")
        missing = df.isnull().sum()
        missing = missing[missing > 0].sort_values(ascending=False)
        if missing.empty:
            st.success("✅ No missing values found.")
        else:
            m_df = missing.reset_index()
            m_df.columns = ["Column", "Missing"]
            m_df["Pct"] = (m_df["Missing"] / len(df) * 100).round(2)
            st.dataframe(m_df, use_container_width=True)

    # ── 1 DEMOGRAPHICS ────────────────────────────────────────────────────────
    with tabs[1]:
        st.subheader("👥 Respondent Demographics")
        col1, col2 = st.columns(2)

        with col1:
            if "Age_Group" in df.columns:
                age_counts = df["Age_Group"].value_counts().reindex(
                    [a for a in AGE_ORDER if a in df["Age_Group"].unique()]
                ).reset_index()
                age_counts.columns = ["Age_Group", "Count"]
                fig = px.bar(age_counts, x="Age_Group", y="Count", color="Age_Group",
                             color_discrete_sequence=BOLD, text="Count")
                fig.update_traces(textposition="outside")
                st.plotly_chart(_layout(fig, "Age Group Distribution"), use_container_width=True)

            if "Occupation" in df.columns:
                occ = df["Occupation"].value_counts().reset_index()
                occ.columns = ["Occupation", "Count"]
                fig = px.pie(occ, names="Occupation", values="Count",
                             hole=0.4, color_discrete_sequence=PASTEL)
                st.plotly_chart(_layout(fig, "Occupation Split"), use_container_width=True)

        with col2:
            if "City_Tier" in df.columns:
                tier = df["City_Tier"].value_counts().reset_index()
                tier.columns = ["City_Tier", "Count"]
                fig = px.bar(tier, x="City_Tier", y="Count", color="City_Tier",
                             color_discrete_sequence=SET2, text="Count")
                fig.update_traces(textposition="outside")
                st.plotly_chart(_layout(fig, "City Tier Distribution"), use_container_width=True)

            if "Age_Group" in df.columns and "Final_Intent" in df.columns:
                ct = pd.crosstab(df["Age_Group"], df["Final_Intent"])
                ct_pct = ct.div(ct.sum(axis=1), axis=0) * 100
                melted = ct_pct.reset_index().melt(id_vars="Age_Group")
                melted.columns = ["Age_Group", "Intent", "%"]
                melted["%"] = pd.to_numeric(melted["%"], errors="coerce").fillna(0)
                melted["label"] = melted["%"].round(1).astype(str) + "%"
                present_intents = melted["Intent"].unique().tolist()
                cmap = {k: v for k, v in INTENT_COLORS.items() if k in present_intents}
                fig2 = px.bar(melted, x="Age_Group", y="%", color="Intent",
                              barmode="stack", text="label",
                              color_discrete_map=cmap if cmap else None)
                st.plotly_chart(_layout(fig2, "Intent % by Age Group"), use_container_width=True)

        if "City_Tier" in df.columns and "Final_Intent" in df.columns:
            st.subheader("📊 City Tier × Purchase Intent")
            ct2 = pd.crosstab(df["City_Tier"], df["Final_Intent"])
            ct2_pct = ct2.div(ct2.sum(axis=1), axis=0) * 100
            melted2 = ct2_pct.reset_index().melt(id_vars="City_Tier")
            melted2.columns = ["City_Tier", "Intent", "%"]
            melted2["%"] = pd.to_numeric(melted2["%"], errors="coerce").fillna(0)
            melted2["label"] = melted2["%"].round(1).astype(str) + "%"
            present_i2 = melted2["Intent"].unique().tolist()
            cmap2 = {k: v for k, v in INTENT_COLORS.items() if k in present_i2}
            fig = px.bar(melted2, x="City_Tier", y="%", color="Intent",
                         barmode="stack", text="label",
                         color_discrete_map=cmap2 if cmap2 else None)
            st.plotly_chart(_layout(fig, "Intent % by City Tier"), use_container_width=True)

    # ── 2 READING HABITS ──────────────────────────────────────────────────────
    with tabs[2]:
        st.subheader("📖 Reading Behaviour Patterns")
        col1, col2 = st.columns(2)

        with col1:
            if "Primary_Format" in df.columns:
                fmt = df["Primary_Format"].value_counts().reset_index()
                fmt.columns = ["Format", "Count"]
                fig = px.bar(fmt, x="Format", y="Count", color="Format",
                             color_discrete_map=FORMAT_COLORS, text="Count")
                fig.update_traces(textposition="outside")
                st.plotly_chart(_layout(fig, "Primary Reading Format"), use_container_width=True)

            if "Monthly_Reading_Hours" in df.columns:
                fig = px.histogram(df, x="Monthly_Reading_Hours", nbins=30,
                                   color_discrete_sequence=[PRIMARY])
                fig.update_traces(marker_line_color=ACCENT, marker_line_width=0.5)
                st.plotly_chart(_layout(fig, "Monthly Reading Hours Distribution"), use_container_width=True)

        with col2:
            if "Reading_Motivation" in df.columns:
                mot = df["Reading_Motivation"].value_counts().reset_index()
                mot.columns = ["Motivation", "Count"]
                fig = px.pie(mot, names="Motivation", values="Count",
                             hole=0.45, color="Motivation",
                             color_discrete_map=MOTIVATION_COLORS)
                st.plotly_chart(_layout(fig, "Reading Motivation Split"), use_container_width=True)

            if "Attention_Span" in df.columns:
                att = df["Attention_Span"].value_counts().reindex(
                    [a for a in ATTENTION_ORDER if a in df["Attention_Span"].unique()]
                ).reset_index()
                att.columns = ["Attention_Span", "Count"]
                fig = px.bar(att, x="Attention_Span", y="Count", color="Attention_Span",
                             color_discrete_sequence=BOLD, text="Count")
                fig.update_traces(textposition="outside")
                st.plotly_chart(_layout(fig, "Attention Span Distribution"), use_container_width=True)

        if "Primary_Format" in df.columns and "Monthly_Reading_Hours" in df.columns:
            st.subheader("📚 Reading Hours by Format")
            fig = px.box(df, x="Primary_Format", y="Monthly_Reading_Hours",
                         color="Primary_Format",
                         color_discrete_map=FORMAT_COLORS)
            st.plotly_chart(_layout(fig, "Reading Hours Distribution by Format"), use_container_width=True)

        if "Reading_Motivation" in df.columns and "Age_Group" in df.columns:
            st.subheader("🎯 Reading Motivation × Age Group")
            ct3 = pd.crosstab(df["Age_Group"], df["Reading_Motivation"])
            ct3_pct = ct3.div(ct3.sum(axis=1), axis=0) * 100
            m3 = ct3_pct.reset_index().melt(id_vars="Age_Group")
            m3.columns = ["Age_Group", "Motivation", "%"]
            m3["label"] = m3["%"].round(0).astype(int).astype(str) + "%"
            fig = px.bar(m3, x="Age_Group", y="%", color="Motivation",
                         barmode="stack", text="label",
                         color_discrete_map=MOTIVATION_COLORS)
            st.plotly_chart(_layout(fig, "Motivation % by Age Group", 440), use_container_width=True)

    # ── 3 PREFERENCES & LIFESTYLE ─────────────────────────────────────────────
    with tabs[3]:
        st.subheader("🎨 Aesthetic & Lifestyle Preferences")

        col1, col2 = st.columns(2)
        with col1:
            if "Aesthetic_Importance" in df.columns:
                aes = df["Aesthetic_Importance"].value_counts().sort_index().reset_index()
                aes.columns = ["Score", "Count"]
                fig = px.bar(aes, x="Score", y="Count",
                             color="Count",
                             color_continuous_scale=["#2a1a3e", PRIMARY, ACCENT],
                             text="Count")
                fig.update_traces(textposition="outside")
                st.plotly_chart(_layout(fig, "Aesthetic Importance Score (1–5)"), use_container_width=True)

        with col2:
            if "Eco_Importance" in df.columns:
                eco = df["Eco_Importance"].value_counts().sort_index().reset_index()
                eco.columns = ["Score", "Count"]
                fig = px.bar(eco, x="Score", y="Count",
                             color="Count",
                             color_continuous_scale=["#2a1a3e", SECONDARY, ACCENT],
                             text="Count")
                fig.update_traces(textposition="outside")
                st.plotly_chart(_layout(fig, "Eco Importance Score (1–5)"), use_container_width=True)

        comp_cols = ["Comp_Tea_Coffee", "Comp_Scented_Candle", "Comp_Music", "Comp_Snacks"]
        available_comp = [c for c in comp_cols if c in df.columns]
        if available_comp:
            st.subheader("☕ Companion Item Usage")
            comp_df = df[available_comp].sum().reset_index()
            comp_df.columns = ["Item", "Count"]
            comp_df["Item"] = comp_df["Item"].str.replace("Comp_", "").str.replace("_", " ")
            comp_df["Pct"] = (comp_df["Count"] / len(df) * 100).round(1)
            fig = px.bar(comp_df.sort_values("Count", ascending=True),
                         x="Count", y="Item", orientation="h",
                         color="Count",
                         color_continuous_scale=["#2a1a3e", PRIMARY, ACCENT],
                         text=comp_df.sort_values("Count", ascending=True)["Pct"].astype(str) + "%")
            fig.update_traces(textposition="outside")
            st.plotly_chart(_layout(fig, "Companion Products (% who use)", 360), use_container_width=True)

        if "Aesthetic_Importance" in df.columns and "Primary_Format" in df.columns:
            st.subheader("🔗 Aesthetic Importance × Primary Format")
            ae_fmt = df.groupby("Primary_Format")["Aesthetic_Importance"].mean().reset_index()
            ae_fmt.columns = ["Format", "Avg_Aesthetic_Score"]
            ae_fmt = ae_fmt.sort_values("Avg_Aesthetic_Score", ascending=False)
            fig = px.bar(ae_fmt, x="Format", y="Avg_Aesthetic_Score",
                         color="Format", text=ae_fmt["Avg_Aesthetic_Score"].round(2),
                         color_discrete_map=FORMAT_COLORS)
            fig.update_traces(textposition="outside")
            st.plotly_chart(_layout(fig, "Avg Aesthetic Score by Format"), use_container_width=True)

    # ── 4 SPEND ANALYSIS ──────────────────────────────────────────────────────
    with tabs[4]:
        st.subheader("💰 Lifestyle Spend Analysis")
        df_s = df.copy()
        df_s["Monthly_Lifestyle_Spend"] = pd.to_numeric(df_s["Monthly_Lifestyle_Spend"], errors="coerce")

        c1, c2, c3, c4 = st.columns(4)
        _kpi(c1, "Mean Spend",   f"₹{df_s['Monthly_Lifestyle_Spend'].mean():,.0f}")
        _kpi(c2, "Median Spend", f"₹{df_s['Monthly_Lifestyle_Spend'].median():,.0f}")
        _kpi(c3, "Max Spend",    f"₹{df_s['Monthly_Lifestyle_Spend'].max():,.0f}")
        _kpi(c4, "Std Dev",      f"₹{df_s['Monthly_Lifestyle_Spend'].std():,.0f}")

        st.markdown("---")

        col1, col2 = st.columns(2)
        with col1:
            fig = px.histogram(df_s, x="Monthly_Lifestyle_Spend",
                               nbins=40, color_discrete_sequence=[PRIMARY])
            fig.update_traces(marker_line_color=ACCENT, marker_line_width=0.5)
            st.plotly_chart(_layout(fig, "Monthly Lifestyle Spend Distribution"), use_container_width=True)

        with col2:
            if "Age_Group" in df.columns:
                fig = px.box(df_s, x="Age_Group", y="Monthly_Lifestyle_Spend",
                             color="Age_Group",
                             category_orders={"Age_Group": AGE_ORDER},
                             color_discrete_sequence=BOLD)
                st.plotly_chart(_layout(fig, "Spend by Age Group"), use_container_width=True)

        if "City_Tier" in df.columns:
            fig = px.box(df_s, x="City_Tier", y="Monthly_Lifestyle_Spend",
                         color="City_Tier",
                         category_orders={"City_Tier": CITY_ORDER},
                         color_discrete_sequence=BOLD)
            st.plotly_chart(_layout(fig, "Spend by City Tier"), use_container_width=True)

        if "Primary_Format" in df.columns:
            st.subheader("📚 Avg Spend by Primary Format")
            fmt_spend = df_s.groupby("Primary_Format")["Monthly_Lifestyle_Spend"].mean().reset_index()
            fmt_spend.columns = ["Format", "Avg_Spend"]
            fmt_spend = fmt_spend.sort_values("Avg_Spend", ascending=False)
            fig = px.bar(fmt_spend, x="Format", y="Avg_Spend",
                         color="Format", text=fmt_spend["Avg_Spend"].round(0),
                         color_discrete_map=FORMAT_COLORS)
            fig.update_traces(texttemplate="₹%{text:,.0f}", textposition="outside")
            st.plotly_chart(_layout(fig, "Average Lifestyle Spend by Reading Format"), use_container_width=True)

        if "Final_Intent" in df.columns:
            st.subheader("🎯 Spend vs Purchase Intent")
            fig = px.box(df_s, x="Final_Intent", y="Monthly_Lifestyle_Spend",
                         color="Final_Intent",
                         color_discrete_map=INTENT_COLORS)
            st.plotly_chart(_layout(fig, "Spend Distribution by Intent"), use_container_width=True)

    # ── 5 PRODUCTS & INVENTORY ────────────────────────────────────────────────
    with tabs[5]:
        st.subheader("📦 Product & Inventory Ownership")

        inv_cols = ["Inv_Kindle", "Inv_Reading_Light", "Inv_Bookmarks",
                    "Inv_Scented_Candles", "Inv_Planner"]
        available_inv = [c for c in inv_cols if c in df.columns]

        if available_inv:
            inv_df = df[available_inv].sum().reset_index()
            inv_df.columns = ["Item", "Count"]
            inv_df["Item"] = inv_df["Item"].str.replace("Inv_", "").str.replace("_", " ")
            inv_df["Pct"] = (inv_df["Count"] / len(df) * 100).round(1)

            col1, col2 = st.columns(2)
            with col1:
                fig = px.bar(inv_df.sort_values("Count", ascending=True),
                             x="Count", y="Item", orientation="h",
                             color="Count",
                             color_continuous_scale=["#2a1a3e", PRIMARY, ACCENT],
                             text=inv_df.sort_values("Count", ascending=True)["Pct"].astype(str) + "%")
                fig.update_traces(textposition="outside")
                st.plotly_chart(_layout(fig, "Inventory Item Ownership (%)", 380), use_container_width=True)

            with col2:
                fig2 = px.pie(inv_df, names="Item", values="Count",
                              hole=0.4, color_discrete_sequence=BOLD)
                st.plotly_chart(_layout(fig2, "Inventory Share"), use_container_width=True)

        comp_cols = ["Comp_Tea_Coffee", "Comp_Scented_Candle", "Comp_Music", "Comp_Snacks"]
        available_comp = [c for c in comp_cols if c in df.columns]

        if available_comp and available_inv:
            st.subheader("🔗 Co-ownership Heatmap (Companion × Inventory)")
            all_items = available_comp + available_inv
            co_df = df[all_items].astype(int)
            corr = co_df.corr()
            corr.index = [c.replace("Comp_", "C:").replace("Inv_", "I:").replace("_", " ") for c in corr.index]
            corr.columns = [c.replace("Comp_", "C:").replace("Inv_", "I:").replace("_", " ") for c in corr.columns]
            fig = px.imshow(corr.round(2),
                            color_continuous_scale=["#0d0d1a", SECONDARY, PRIMARY, ACCENT],
                            text_auto=True)
            st.plotly_chart(_layout(fig, "Product Co-ownership Correlation", 420), use_container_width=True)

    # ── 6 PURCHASE INTENT ─────────────────────────────────────────────────────
    with tabs[6]:
        st.subheader("🎯 Purchase Intent Deep-Dive")

        if "Final_Intent" not in df.columns:
            st.warning("⚠️ Final_Intent column not found in dataset.")
        else:
            c1, c2, c3 = st.columns(3)
            for intent, col_w in zip(["Yes", "No", "Maybe"], [c1, c2, c3]):
                cnt = (df["Final_Intent"] == intent).sum()
                pct = cnt / len(df) * 100
                _kpi(col_w, f"Intent: {intent}", f"{cnt:,}", f"{pct:.1f}%")

            st.markdown("---")

            if "Primary_Format" in df.columns:
                st.subheader("📚 Intent by Primary Format")
                ct = pd.crosstab(df["Primary_Format"], df["Final_Intent"])
                ct_pct = ct.div(ct.sum(axis=1), axis=0) * 100
                m = ct_pct.reset_index().melt(id_vars="Primary_Format")
                m.columns = ["Format", "Intent", "%"]
                m["%"] = pd.to_numeric(m["%"], errors="coerce").fillna(0)
                m["label"] = m["%"].round(1).astype(str) + "%"
                cmap = {k: v for k, v in INTENT_COLORS.items() if k in m["Intent"].unique()}
                fig = px.bar(m, x="Format", y="%", color="Intent", barmode="stack",
                             text="label", color_discrete_map=cmap if cmap else None)
                st.plotly_chart(_layout(fig, "Purchase Intent % by Reading Format", 440), use_container_width=True)

            if "Reading_Motivation" in df.columns:
                st.subheader("🧠 Intent × Reading Motivation")
                ct2 = pd.crosstab(df["Reading_Motivation"], df["Final_Intent"])
                ct2_pct = ct2.div(ct2.sum(axis=1), axis=0) * 100
                fig2 = px.imshow(ct2_pct.round(1),
                                 color_continuous_scale=["#0d0d1a", SECONDARY, PRIMARY, ACCENT],
                                 text_auto=True)
                st.plotly_chart(_layout(fig2, "Motivation vs Intent Heatmap (% row)", 380), use_container_width=True)

            if "Aesthetic_Importance" in df.columns:
                st.subheader("🎨 Aesthetic Importance vs Intent")
                ae_intent = df.groupby("Final_Intent")["Aesthetic_Importance"].mean().reset_index()
                ae_intent.columns = ["Intent", "Avg_Aesthetic"]
                cmap3 = {k: v for k, v in INTENT_COLORS.items() if k in ae_intent["Intent"].unique()}
                fig3 = px.bar(ae_intent, x="Intent", y="Avg_Aesthetic",
                              color="Intent", text=ae_intent["Avg_Aesthetic"].round(2),
                              color_discrete_map=cmap3 if cmap3 else None)
                fig3.update_traces(textposition="outside")
                st.plotly_chart(_layout(fig3, "Avg Aesthetic Importance by Intent"), use_container_width=True)

            if "Occupation" in df.columns:
                st.subheader("💼 Intent by Occupation")
                ct4 = pd.crosstab(df["Occupation"], df["Final_Intent"])
                ct4_pct = ct4.div(ct4.sum(axis=1), axis=0) * 100
                m4 = ct4_pct.reset_index().melt(id_vars="Occupation")
                m4.columns = ["Occupation", "Intent", "%"]
                m4["%"] = pd.to_numeric(m4["%"], errors="coerce").fillna(0)
                m4["label"] = m4["%"].round(1).astype(str) + "%"
                cmap4 = {k: v for k, v in INTENT_COLORS.items() if k in m4["Intent"].unique()}
                fig4 = px.bar(m4, x="Occupation", y="%", color="Intent", barmode="stack",
                              text="label", color_discrete_map=cmap4 if cmap4 else None)
                st.plotly_chart(_layout(fig4, "Intent % by Occupation", 440), use_container_width=True)
