import re
import itertools
import pandas as pd
import streamlit as st

CSV_PATH = "data/ajd_all_products.csv"

@st.cache_data
def load_products(csv_path=CSV_PATH):
    df = pd.read_csv(csv_path, encoding="utf-8-sig")

    if "service_type" not in df.columns:
        for alt in ["category", "type", "product_type"]:
            if alt in df.columns:
                df = df.rename(columns={alt: "service_type"})
                break

    if "brand" not in df.columns:
        for alt in ["brandName", "brand_name"]:
            if alt in df.columns:
                df = df.rename(columns={alt: "brand"})
                break

    for col in ["monthly_fee", "discount_fee", "average_score", "review_count"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def parse_budget_won(text):
    if not text:
        return None
    s = str(text).replace(",", "").replace(" ", "")
    nums = re.findall(r"\d+", s)
    if not nums:
        return None
    n = int(nums[0])
    if "만" in s:
        n *= 10000
    return n


def recommend(df, budget_won, needed_types, k=10, use_card_discount=False):
    cand = df.copy()

    if needed_types:
        cand = cand[cand["service_type"].isin(needed_types)]

    if "monthly_fee" in cand.columns:
        cand["monthly_fee"] = pd.to_numeric(cand["monthly_fee"], errors="coerce")
    else:
        cand["monthly_fee"] = pd.NA

    if "discount_fee" in cand.columns:
        cand["discount_fee"] = pd.to_numeric(cand["discount_fee"], errors="coerce")
    else:
        cand["discount_fee"] = pd.NA

    if use_card_discount:
        cand["_effective_fee"] = cand["discount_fee"].fillna(cand["monthly_fee"])

        if budget_won is not None:
            cand = cand[cand["_effective_fee"].fillna(10**18) <= budget_won]

        sort_cols = ["_effective_fee", "monthly_fee"]
        if "average_score" in cand.columns:
            sort_cols.append("average_score")
        if "review_count" in cand.columns:
            sort_cols.append("review_count")

        asc = [True, True] + [False] * (len(sort_cols) - 2)
        cand = cand.sort_values(by=sort_cols, ascending=asc, na_position="last")

        cols = [c for c in ["service_type", "brand", "name", "monthly_fee", "discount_fee", "average_score", "review_count"] if c in cand.columns]
        out = cand[cols].head(k).reset_index(drop=True)
        out.insert(0, "price_basis", "카드할인")
        return out

    else:
        if budget_won is not None:
            cand = cand[cand["monthly_fee"].fillna(10**18) <= budget_won]

        sort_cols = ["monthly_fee"]
        if "average_score" in cand.columns:
            sort_cols.append("average_score")
        if "review_count" in cand.columns:
            sort_cols.append("review_count")

        asc = [True] + [False] * (len(sort_cols) - 1)
        cand = cand.sort_values(by=sort_cols, ascending=asc, na_position="last")

        cols = [c for c in ["service_type", "brand", "name", "monthly_fee", "average_score", "review_count"] if c in cand.columns]
        out = cand[cols].head(k).reset_index(drop=True)
        out.insert(0, "price_basis", "정상요금")
        return out


def recommend_bundle(df, budget_won, needed_types, k=3, use_card_discount=False, candidates_per_type=20):
    needed_types = [t for t in (needed_types or []) if t]
    needed_types = list(dict.fromkeys(needed_types))

    if budget_won is None or budget_won <= 0:
        return pd.DataFrame()

    if len(needed_types) == 0:
        return pd.DataFrame()

    cand = df.copy()
    cand = cand[cand["service_type"].isin(needed_types)].copy()

    cand["monthly_fee"] = pd.to_numeric(cand.get("monthly_fee"), errors="coerce")
    if "discount_fee" in cand.columns:
        cand["discount_fee"] = pd.to_numeric(cand.get("discount_fee"), errors="coerce")
    else:
        cand["discount_fee"] = pd.NA

    if use_card_discount:
        cand["_effective_fee"] = cand["discount_fee"].fillna(cand["monthly_fee"])
    else:
        cand["_effective_fee"] = cand["monthly_fee"]

    if len(needed_types) >= 3:
        candidates_per_type = min(candidates_per_type, 12)
    if len(needed_types) >= 4:
        candidates_per_type = min(candidates_per_type, 8)

    by_type = {}
    for t in needed_types:
        sub = cand[cand["service_type"] == t].copy()
        if len(sub) == 0:
            return pd.DataFrame()

        sort_cols = ["_effective_fee"]
        if "average_score" in sub.columns:
            sort_cols.append("average_score")
        if "review_count" in sub.columns:
            sort_cols.append("review_count")

        asc = [True] + [False] * (len(sort_cols) - 1)
        sub = sub.sort_values(sort_cols, ascending=asc, na_position="last")
        by_type[t] = sub.head(candidates_per_type).to_dict(orient="records")

    combos = itertools.product(*[by_type[t] for t in needed_types])

    rows = []
    for combo in combos:
        total = 0.0
        ok = True
        for item in combo:
            fee = item.get("_effective_fee")
            if fee is None or fee != fee:
                ok = False
                break
            total += float(fee)

        if not ok:
            continue

        if total <= budget_won:
            row = {
                "price_basis": "카드할인" if use_card_discount else "정상요금",
                "total_fee": int(total),
            }
            for idx, (t, item) in enumerate(zip(needed_types, combo), start=1):
                row[f"type_{idx}"] = t
                row[f"name_{idx}"] = item.get("name")
                row[f"brand_{idx}"] = item.get("brand")
                row[f"monthly_fee_{idx}"] = item.get("monthly_fee")
                if use_card_discount:
                    row[f"discount_fee_{idx}"] = item.get("discount_fee")
            rows.append(row)

    if not rows:
        return pd.DataFrame()

    out = pd.DataFrame(rows)
    out = out.sort_values(["total_fee"], ascending=[True]).head(k).reset_index(drop=True)
    return out
