import pandas as pd
import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# Column categories
# ─────────────────────────────────────────────────────────────────────────────
AGE_ORDER        = ["18-24", "25-34", "35+"]
CITY_ORDER       = ["Tier 1", "Tier 2", "Tier 3"]
FORMAT_ORDER     = ["Physical Books", "E-books/Kindle", "Audiobooks", "Hybrid"]
ATTENTION_ORDER  = ["<15m", "15-30m", "30-60m", "1hr+"]
INTENT_ORDER     = ["Yes", "No", "Maybe"]

INTENT_COLORS = {
    "Yes":   "#4CAF50",
    "No":    "#F44336",
    "Maybe": "#FF9800",
}

FORMAT_COLORS = {
    "Physical Books":  "#A855F7",
    "E-books/Kindle":  "#EC4899",
    "Audiobooks":      "#26C6DA",
    "Hybrid":          "#FF9800",
}

MOTIVATION_COLORS = {
    "Learn":  "#A855F7",
    "Escape": "#EC4899",
    "Status": "#FF9800",
    "Detox":  "#4CAF50",
}

PRIMARY   = "#A855F7"
SECONDARY = "#7C3AED"
ACCENT    = "#EC4899"

COMP_COLS = ["Comp_Tea_Coffee", "Comp_Scented_Candle", "Comp_Music", "Comp_Snacks"]
INV_COLS  = ["Inv_Kindle", "Inv_Reading_Light", "Inv_Bookmarks", "Inv_Scented_Candles", "Inv_Planner"]


# ─────────────────────────────────────────────────────────────────────────────
# I/O
# ─────────────────────────────────────────────────────────────────────────────
def load_data(file) -> pd.DataFrame:
    df = pd.read_csv(file)
    df["Monthly_Reading_Hours"]  = pd.to_numeric(df["Monthly_Reading_Hours"],  errors="coerce")
    df["Monthly_Lifestyle_Spend"] = pd.to_numeric(df["Monthly_Lifestyle_Spend"], errors="coerce")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Full preprocessing pipeline
# ─────────────────────────────────────────────────────────────────────────────
def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with all columns ready for ML (object cols label-encoded)."""
    df = df.copy()
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Encode for ML  (returns X, y)
# ─────────────────────────────────────────────────────────────────────────────
def encode_for_model(df: pd.DataFrame, target_col=None):
    from sklearn.preprocessing import LabelEncoder
    df = df.copy()
    y = None
    if target_col and target_col in df.columns:
        y = df[target_col]
        df = df.drop(columns=[target_col])
    if "Respondent_ID" in df.columns:
        df = df.drop(columns=["Respondent_ID"])
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = LabelEncoder().fit_transform(df[col].astype(str))
    return df, y


# ─────────────────────────────────────────────────────────────────────────────
# Segment helper
# ─────────────────────────────────────────────────────────────────────────────
def build_segment_profile(df: pd.DataFrame, segment_col: str) -> pd.DataFrame:
    """Group-level summary for a categorical column used as 'segment'."""
    df2 = df.copy()
    df2["Monthly_Lifestyle_Spend"] = pd.to_numeric(df2["Monthly_Lifestyle_Spend"], errors="coerce")
    agg = (
        df2.groupby(segment_col)
        .agg(
            Count=("Monthly_Lifestyle_Spend", "count"),
            Avg_Spend=("Monthly_Lifestyle_Spend", "mean"),
            Median_Spend=("Monthly_Lifestyle_Spend", "median"),
        )
        .round(0)
        .reset_index()
    )
    agg["Share_%"] = (agg["Count"] / agg["Count"].sum() * 100).round(1)
    if "Final_Intent" in df2.columns:
        yes_rate = (
            df2[df2["Final_Intent"] == "Yes"]
            .groupby(segment_col).size()
            / df2.groupby(segment_col).size() * 100
        ).round(1)
        agg["Intent_Yes_%"] = agg[segment_col].map(yes_rate).fillna(0)
    return agg
