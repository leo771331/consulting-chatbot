import os
import re
from typing import List, Optional
import pandas as pd
import streamlit as st


def _to_int(v) -> Optional[int]:
    if v is None:
        return None
    if isinstance(v, (int, float)) and not pd.isna(v):
        return int(v)
    s = str(v)
    nums = re.findall(r"\d+", s)
    if not nums:
        return None
    return int("".join(nums))


@st.cache_data(show_spinner=False)
def load_products(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if "monthly_fee" in df.columns:
        df["monthly_fee_int"] = df["monthly_fee"].apply(_to_int)
    else:
        df["monthly_fee_int"] = None
    if "discount_fee" in df.columns:
        df["discount_fee_int"] = df["discount_fee"].apply(_to_int)
    else:
        df["discount_fee_int"] = None
    return df


def recommend(df: pd.DataFrame, needs: List[str], budget: int, top_k: int = 3) -> pd.DataFrame:
    if not needs:
        return df.head(0)

    per = max(int(budget / len(needs)), 0)
    picks = []

    for need in needs:
        sub = df[df.get("service_type") == need].copy()
        if sub.empty:
            continue

        sub["effective_fee"] = sub["discount_fee_int"].fillna(sub["monthly_fee_int"])
        sub = sub.dropna(subset=["effective_fee"]).copy()
        if sub.empty:
            continue

        within = sub[sub["effective_fee"] <= per]
        if within.empty:
            within = sub

        within["average_score"] = pd.to_numeric(within.get("average_score"), errors="coerce")
        within["review_count"] = pd.to_numeric(within.get("review_count"), errors="coerce")

        within = within.sort_values(
            by=["effective_fee", "average_score", "review_count"],
            ascending=[True, False, False],
            na_position="last",
        )

        pick = within.head(top_k).copy()
        pick["need"] = need
        pick["budget_per_item"] = per
        picks.append(pick)

    if not picks:
        return df.head(0)

    out = pd.concat(picks, ignore_index=True)
    cols = [
        "need",
        "name",
        "brand",
        "monthly_fee",
        "discount_fee",
        "average_score",
        "review_count",
        "budget_per_item",
    ]
    cols = [c for c in cols if c in out.columns]
    return out[cols]


def default_csv_path() -> str:
    here = os.path.dirname(os.path.dirname(__file__))
    return os.path.join(here, "data", "ajd_all_products.csv")
