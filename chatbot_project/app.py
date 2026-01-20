import os
import json
import re
import html as _html
from urllib.parse import quote

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS

from utils.recommender import load_products, parse_budget_won

st.set_page_config(page_title="가전 렌탈 RAG 챗봇", layout="wide")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
INDEX_DIR = os.path.join(DATA_DIR, "faiss_index")
BY_TYPE_DIR = os.path.join(INDEX_DIR, "by_type")

OLLAMA_CHAT_MODEL = "gemma3"
OLLAMA_EMBED_MODEL = "nomic-embed-text"

# ----------------
# 1) Session State 초기화
# ----------------
st.session_state.setdefault("messages", [])
st.session_state.setdefault("awaiting_followup", False)
st.session_state.setdefault("followup_question", None)
st.session_state.setdefault("last_plan", None)

st.session_state.setdefault("pending_query", None)
st.session_state.setdefault("pending_types", None)

st.session_state.setdefault("preset_budget_text", "")
st.session_state.setdefault("preset_use_card", False)
st.session_state.setdefault("preset_types", [])

st.markdown(
    """
    <style>
    .muted { color: rgba(255,255,255,0.70); font-size: 12px; }
    .ajd-link { color: #93c5fd !important; text-decoration: none; font-weight: 800; }
    .ajd-link:hover { text-decoration: underline; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------
# 2) 대화 UI 유틸
# ----------------
def add_msg(role: str, content: str):
    st.session_state.messages.append({"role": role, "content": content})

def render_history():
    for m in st.session_state.messages:
        with st.chat_message(m.get("role", "assistant")):
            st.markdown(m.get("content", ""))

def _trigger_quick_select(selected_types, msg):
    st.session_state.pending_types = selected_types
    st.session_state.pending_query = msg
    st.rerun()

def _reset_chat():
    st.session_state.messages = []
    st.session_state.awaiting_followup = False
    st.session_state.followup_question = None
    st.session_state.pending_query = None
    st.session_state.pending_types = None
    st.session_state.last_plan = None

def _reset_preset():
    st.session_state.preset_budget_text = ""
    st.session_state.preset_use_card = False
    st.session_state.preset_types = []
    st.session_state.pending_query = None
    st.session_state.pending_types = None

# ----------------
# 3) 텍스트/출력 Sanitizing
# ----------------
def _clean_text(x: str) -> str:
    if not isinstance(x, str):
        x = str(x)
    x = _html.unescape(x)
    x = re.sub(r"```.*?```", "", x, flags=re.DOTALL)
    x = re.sub(r"<script.*?>.*?</script>", " ", x, flags=re.IGNORECASE | re.DOTALL)
    x = re.sub(r"<style.*?>.*?</style>", " ", x, flags=re.IGNORECASE | re.DOTALL)
    x = re.sub(r"<[^>]+>", " ", x)
    x = x.replace("<", " ").replace(">", " ")
    x = re.sub(r"\s+", " ", x).strip()
    return x

def sanitize_llm_output_100(text: str) -> str:
    """LLM 출력에서 HTML/코드블록/위험 요소 제거 + 링크 형식 강제"""
    if not isinstance(text, str):
        text = str(text)
    text = _html.unescape(text)
    text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)

    lines = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            lines.append(s)
            continue

        if "<" in s or ">" in s:
            continue
        if re.search(r"\b(div|span|style|class|href|script|html|body|head)\b", s, flags=re.IGNORECASE):
            continue

        lines.append(s)

    out = "\n".join(lines)
    out = re.sub(r"\n{3,}", "\n\n", out).strip()

    def _linkify(m):
        url = m.group(1).strip()
        return f"링크: [아정당 바로가기 →]({url})"

    out = re.sub(r"링크:\s*(https?://\S+)", _linkify, out)
    return out

def extract_followup_question(text: str) -> str | None:
    if not isinstance(text, str):
        text = str(text)

    m = re.search(r"추가 질문:\s*(.+)", text)
    if not m:
        return None

    q = m.group(1).strip()
    if q in {"없음", "-", "없습니다", "해당 없음", "없어요"}:
        return None
    if len(q) < 2:
        return None
    return q

# ----------------
# 4) 규칙 기반 필터링 (키워드)
# ----------------
def _norm(s: str) -> str:
    s = "" if s is None else str(s)
    s = s.lower()
    s = re.sub(r"\s+", " ", s).strip()
    return s

def _build_text_blob(df: pd.DataFrame) -> pd.Series:
    cols = []
    for c in ["name", "brand", "modelName", "description", "detail_name", "specs_text"]:
        if c in df.columns:
            cols.append(df[c].fillna("").astype(str))
    if not cols:
        return pd.Series([""] * len(df), index=df.index)
    blob = cols[0]
    for x in cols[1:]:
        blob = blob + " " + x
    return blob

def apply_rule_filters(df: pd.DataFrame, user_text: str) -> pd.DataFrame:
    if len(df) == 0:
        return df

    t = _norm(user_text)
    out = df.copy()

    if "_blob" not in out.columns:
        out["_blob"] = _build_text_blob(out).map(_norm)

    rules = []
    if any(k in t for k in ["얼음", "제빙"]):
        rules.append(["얼음", "제빙"])
    if any(k in t for k in ["냉온", "냉수", "온수"]):
        rules.append(["냉온", "냉수", "온수"])
    if "직수" in t:
        rules.append(["직수"])
    if any(k in t for k in ["살균", "자동살균", "uv"]):
        rules.append(["살균", "자동살균", "uv"])
    if "무전원" in t:
        rules.append(["무전원"])
    if any(k in t for k in ["소형", "슬림", "미니"]):
        rules.append(["소형", "슬림", "미니"])
    if any(k in t for k in ["대형", "대용량"]):
        rules.append(["대형", "대용량"])

    for keys in rules:
        pat = "|".join(re.escape(k) for k in keys)
        narrowed = out[out["_blob"].str.contains(pat, na=False)]
        if len(narrowed) == 0:
            return df.copy()
        out = narrowed

    return out

def is_out_of_scope(user_text: str, supported_types: list[str]) -> bool:
    t = _norm(user_text)
    oos_keywords = [
        "자동차", "승용차", "suv", "전기차", "중고차", "트럭", "오토바이", "바이크",
        "보험", "주식", "코인", "부동산", "대출",
    ]
    if any(k in t for k in oos_keywords):
        return True

    has_type_hint = any(_norm(x) in t for x in supported_types)
    if not has_type_hint and len(t) <= 8 and ("추천" in t):
        return True

    return False

# ----------------
# 5) 플랜 저장/요약 (후속질문 대응)
# ----------------
def store_last_plan(mode: str, budget: int | None, types: list[str], use_card: bool, combo_rows: list[dict], top_rows: list[dict]):
    st.session_state.last_plan = {
        "mode": mode,
        "budget": budget,
        "types": types,
        "use_card": bool(use_card),
        "combo": combo_rows,
        "top": top_rows,
    }

def load_last_plan():
    return st.session_state.get("last_plan", None)

def summarize_last_plan_for_prompt(plan: dict) -> str:
    if not plan:
        return "(이전 추천 없음)"
    lines = []
    b = plan.get("budget")
    lines.append(f"- 예산: {f'{b:,}원' if b is not None else '미입력'}")
    lines.append(f"- 요청 카테고리: {', '.join(plan.get('types') or []) if plan.get('types') else '미확정'}")
    lines.append(f"- 카드할인가 기준: {'ON' if plan.get('use_card') else 'OFF'}")

    if plan.get("combo"):
        best = plan["combo"][0]
        lines.append(f"- 이전 조합 TOP1 합계: {int(best.get('total', 0)):,}원")
        for it in best.get("items", []):
            lines.append(f"  · {it.get('service_type')} / {it.get('name')} / {int(it.get('eff_price', 0)):,}원")
    elif plan.get("top"):
        lines.append("- 이전 TOP 추천:")
        for it in plan["top"][:3]:
            lines.append(f"  · {it.get('service_type')} / {it.get('name')} / {int(it.get('eff_price', 0)):,}원")
    return "\n".join(lines)

# ----------------
# 6) 가격/랭킹/추천 로직
# ----------------
def ajd_search_url(query: str) -> str:
    q = quote(str(query))
    return f"https://www.ajd.co.kr/electronics/search-result?page=0&searchValue={q}&sort=favorite"

def _fmt_won(x):
    try:
        if x is None or (x != x):
            return "-"
        return f"{int(float(x)):,}원"
    except:
        return "-"

def _safe_str(x):
    return "-" if x is None else str(x)

def _to_num(s):
    return pd.to_numeric(s, errors="coerce")

def _effective_price(df: pd.DataFrame, use_card_discount: bool) -> pd.Series:
    m = _to_num(df.get("monthly_fee"))
    d = _to_num(df.get("discount_fee"))
    if not use_card_discount:
        return m
    return d.fillna(m)

def _ensure_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "service_type" not in out.columns:
        for alt in ["category", "type", "product_type"]:
            if alt in out.columns:
                out = out.rename(columns={alt: "service_type"})
                break
    if "brand" not in out.columns:
        for alt in ["brandName", "brand_name"]:
            if alt in out.columns:
                out = out.rename(columns={alt: "brand"})
                break
    for col in ["monthly_fee", "discount_fee", "average_score", "review_count"]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out

def _rank_df(df: pd.DataFrame) -> pd.DataFrame:
    tmp = df.copy()
    tmp["average_score"] = _to_num(tmp.get("average_score"))
    tmp["review_count"] = _to_num(tmp.get("review_count"))
    tmp = tmp.sort_values(
        by=["eff_price", "average_score", "review_count"],
        ascending=[True, False, False],
        na_position="last",
    )
    return tmp

def _filter_df(df: pd.DataFrame, budget: int | None, types: list[str], use_card_discount: bool) -> pd.DataFrame:
    out = df.copy()
    if types:
        out = out[out["service_type"].isin(types)]
    out["eff_price"] = _effective_price(out, use_card_discount)
    if budget is not None:
        out = out[out["eff_price"] <= budget]
    return out

def _top_products(df: pd.DataFrame, k: int = 30) -> pd.DataFrame:
    if len(df) == 0:
        return df
    return _rank_df(df).head(k)

def _combo_min_possible(df: pd.DataFrame, types: list[str], use_card_discount: bool) -> int | None:
    if len(types) < 2:
        return None
    mins = []
    for t in types:
        sub = df[df["service_type"] == t].copy()
        if len(sub) == 0:
            return None
        sub["eff_price"] = _effective_price(sub, use_card_discount)
        sub = sub.dropna(subset=["eff_price"]).sort_values("eff_price", ascending=True)
        if len(sub) == 0:
            return None
        mins.append(int(sub.iloc[0]["eff_price"]))
    return sum(mins) if mins else None

def _top_combo(df: pd.DataFrame, types: list[str], budget: int | None, use_card_discount: bool, cand_per_type: int = 20) -> list[dict]:
    if len(types) < 2:
        return []
    pools = []
    for t in types:
        sub = df[df["service_type"] == t].copy()
        sub["eff_price"] = _effective_price(sub, use_card_discount)
        sub = _rank_df(sub).head(cand_per_type)
        if len(sub) == 0:
            return []
        pools.append(sub.to_dict(orient="records"))

    if len(pools) > 3:
        pools = pools[:3]
        types = types[:3]

    results = []
    if len(pools) == 2:
        for a in pools[0]:
            for b in pools[1]:
                total = (a.get("eff_price") or 0) + (b.get("eff_price") or 0)
                if budget is None or total <= budget:
                    results.append({"items": [a, b], "total": total})
    else:
        for a in pools[0]:
            for b in pools[1]:
                for c in pools[2]:
                    total = (a.get("eff_price") or 0) + (b.get("eff_price") or 0) + (c.get("eff_price") or 0)
                    if budget is None or total <= budget:
                        results.append({"items": [a, b, c], "total": total})

    results.sort(key=lambda r: (r["total"] if r["total"] is not None else 10**18))
    return results[:3]

# ----------------
# 7) 카드 UI 렌더링
# ----------------
def _card_html(item: dict) -> str:
    name = _safe_str(item.get("name"))
    brand = _safe_str(item.get("brand"))
    service_type = _safe_str(item.get("service_type"))
    url = ajd_search_url(name)
    return f"""
    <div style="border:1px solid rgba(255,255,255,0.14); border-radius:14px; padding:14px; background:#0f1115; color:rgba(255,255,255,0.92);">
      <div style="color:rgba(255,255,255,0.70); font-size:12px;">{service_type}</div>
      <div style="font-size:16px; font-weight:900; margin-top:6px; line-height:1.25;">{name}</div>
      <div style="color:rgba(255,255,255,0.70); font-size:12px; margin-top:6px;">브랜드: {brand}</div>
      <div style="margin-top:10px; font-size:18px; font-weight:900;">{_fmt_won(item.get("eff_price"))}</div>
      <div style="color:rgba(255,255,255,0.70); font-size:12px;">월요금: {_fmt_won(item.get("monthly_fee"))} · 카드할인시: {_fmt_won(item.get("discount_fee"))}</div>
      <div style="color:rgba(255,255,255,0.70); font-size:12px; margin-top:6px;">랭킹점수: {_safe_str(item.get("average_score"))} · 리뷰: {_safe_str(item.get("review_count"))}</div>
      <div style="margin-top:10px;">
        <a href="{url}" target="_blank" rel="noopener noreferrer" style="color:#93c5fd; text-decoration:none; font-weight:800;">아정당에서 검색 결과 보기 →</a>
      </div>
    </div>
    """

def render_cards_components(title: str, items: list[dict]):
    if not items:
        return
    cols = min(3, len(items))
    grid = f"""
    <div style="margin: 6px 0 10px 0;">
      <div style="font-weight:900; font-size:15px; margin: 4px 0 10px 0; color: rgba(255,255,255,0.92);">{title}</div>
      <div style="display:grid; grid-template-columns: repeat({cols}, minmax(0, 1fr)); gap:12px;">
        {''.join(_card_html(x) for x in items)}
      </div>
    </div>
    """
    components.html(grid, height=420, scrolling=False)

# ----------------
# 8) 유사도 검색 (RAG: FAISS + OllamaEmbeddings)
# ----------------
def _docs_to_context(docs, max_chars=2200) -> str:
    chunks, cur = [], 0
    for d in docs:
        txt = (d.page_content or "").strip()
        txt = _clean_text(txt)
        if not txt:
            continue
        if cur + len(txt) > max_chars:
            remain = max_chars - cur
            if remain <= 0:
                break
            txt = txt[:remain]
        chunks.append(txt)
        cur += len(txt)
    return "\n\n---\n\n".join(chunks) if chunks else ""

def _find_type_map(by_type_dir: str) -> dict:
    if not os.path.isdir(by_type_dir):
        return {}
    for fn in os.listdir(by_type_dir):
        if fn.lower().endswith(".json"):
            p = os.path.join(by_type_dir, fn)
            try:
                with open(p, "r", encoding="utf-8") as f:
                    obj = json.load(f)
                if isinstance(obj, dict):
                    return obj
            except:
                pass
    return {}

def _type_dir_for(service_type: str, type_map: dict) -> str:
    if type_map and service_type in type_map:
        return os.path.join(BY_TYPE_DIR, type_map[service_type])
    return os.path.join(BY_TYPE_DIR, service_type)

def _global_index_exists() -> bool:
    return os.path.exists(os.path.join(INDEX_DIR, "index.faiss")) and os.path.exists(os.path.join(INDEX_DIR, "index.pkl"))

@st.cache_data
def _df():
    return _ensure_columns(load_products())

@st.cache_resource
def _load_vs(index_path: str):
    embeddings = OllamaEmbeddings(model=OLLAMA_EMBED_MODEL)
    return FAISS.load_local(index_path, embeddings, allow_dangerous_deserialization=True)

RAG_MIN_RELEVANCE = 0.35

def _as_relevance(score: float) -> float:
    try:
        return 1.0 / (1.0 + float(score))
    except:
        return 0.0

def _similarity_search_relevance(vs, query: str, k: int):
    if hasattr(vs, "similarity_search_with_relevance_scores"):
        pairs = vs.similarity_search_with_relevance_scores(query, k=k)
        return [(d, float(rel)) for d, rel in pairs]

    if hasattr(vs, "similarity_search_with_score"):
        pairs = vs.similarity_search_with_score(query, k=k)
        return [(d, _as_relevance(score)) for d, score in pairs]

    docs = vs.similarity_search(query, k=k)
    return [(d, 1.0) for d in docs]

def _rag_search_global(query: str, k: int):
    if not _global_index_exists():
        return []
    try:
        vs = _load_vs(INDEX_DIR)
        pairs = _similarity_search_relevance(vs, query, k=k)
        pairs = [(d, rel) for d, rel in pairs if rel >= RAG_MIN_RELEVANCE]
        return [d for d, _ in pairs]
    except:
        return []

def _rag_search_by_type(query: str, types: list[str], type_map: dict, k_each: int):
    docs_all = []
    for t in types:
        t_dir = _type_dir_for(t, type_map)
        if not os.path.isdir(t_dir):
            continue
        try:
            vs = _load_vs(t_dir)
            pairs = _similarity_search_relevance(vs, query, k=k_each)
            pairs = [(d, rel) for d, rel in pairs if rel >= RAG_MIN_RELEVANCE]
            docs_all.extend([d for d, _ in pairs])
        except:
            continue

    seen, uniq = set(), []
    for d in docs_all:
        name = (d.metadata or {}).get("name")
        key = name or (d.page_content or "")[:80]
        if key in seen:
            continue
        seen.add(key)
        uniq.append(d)
    return uniq

# ----------------
# 9) LLM 템플릿 생성(출력 고정)
# ----------------
def _combo_template_for_llm(combo_rows: list[dict]) -> str:
    if not combo_rows:
        return "(조합 후보 없음)"
    blocks = []
    for i, r in enumerate(combo_rows, 1):
        blocks.append(f"[조합 TOP {i}] 합계: {_fmt_won(r.get('total'))}")
        for it in r.get("items", []):
            tp = _safe_str(it.get("service_type"))
            nm = _safe_str(it.get("name"))
            pr = _fmt_won(it.get("eff_price"))
            lk = ajd_search_url(nm)
            blocks.append(f"- 카테고리: {tp}")
            blocks.append(f"  제품명: {nm}")
            blocks.append(f"  가격: {pr}")
            blocks.append(f"  링크: {lk}")
            blocks.append("  이유:")
        blocks.append("")
    return "\n".join(blocks).strip()

def _single_template_for_llm(top3: list[dict]) -> str:
    if not top3:
        return "(단일 후보 없음)"
    blocks = ["[단일 TOP 3]"]
    for it in top3:
        nm = _safe_str(it.get("name"))
        tp = _safe_str(it.get("service_type"))
        pr = _fmt_won(it.get("eff_price"))
        lk = ajd_search_url(nm)
        blocks.append(f"- 카테고리: {tp}")
        blocks.append(f"  제품명: {nm}")
        blocks.append(f"  가격: {pr}")
        blocks.append(f"  링크: {lk}")
        blocks.append("  이유:")
    return "\n".join(blocks).strip()

# ============================================================
# 10) 메인 UI/흐름
# ============================================================
df = _df()
all_types = sorted(df["service_type"].dropna().unique().tolist())
type_map = _find_type_map(BY_TYPE_DIR)

st.markdown("## 📺 가전 렌탈 상담")

with st.expander("✅ 추천 조건 입력(미리 설정)", expanded=True):
    c1, c2 = st.columns([2.2, 1.2])
    with c1:
        st.text_input("월 예산 (예: 3만원 / 30000원)", key="preset_budget_text")
    with c2:
        st.checkbox("카드할인가 기준 추천", key="preset_use_card")
    st.multiselect("원하는 가전(여러 개 가능)", options=all_types, key="preset_types")
    colA, colB = st.columns(2)
    colA.button("대화 초기화", on_click=_reset_chat)
    colB.button("조건 초기화", on_click=_reset_preset)

render_history()

if st.session_state.pending_query is None:
    user_msg = st.chat_input("예: 월 5만원 정수기+TV 추천 / 제습기 가성비 추천")
else:
    user_msg = st.session_state.pending_query
    st.session_state.pending_query = None

if not user_msg or str(user_msg).strip() == "":
    with st.chat_message("assistant"):
        st.markdown("어떤 가전을 찾으세요? 아래에서 선택하면 바로 추천을 시작합니다.")
        quick = ["정수기", "비데", "공기청정기", "TV", "에어컨", "제습기", "세탁기", "건조기", "로봇청소기"]
        candidates = [q for q in quick if q in all_types][:9]
        cols = st.columns(3)
        for i, t in enumerate(candidates):
            with cols[i % 3]:
                if st.button(f"📌 {t}", key=f"home_{t}", use_container_width=True):
                    _trigger_quick_select([t], msg=f"{t} 추천해줘")
    st.stop()

user_msg = str(user_msg).strip()

if is_out_of_scope(user_msg, all_types):
    msg = (
        "죄송해요. 저는 **아정당 가전 렌탈 데이터** 기반 추천만 할 수 있어요.\n\n"
        "자동차/차량 같은 상품은 데이터에 없어서 추천이 불가능합니다.\n\n"
        "예) `월 3만원 정수기 추천`, `TV + 정수기 조합 추천` 처럼 가전을 말해줘요."
    )
    add_msg("assistant", msg)
    with st.chat_message("assistant"):
        st.markdown(msg)
    st.stop()

prev_plan = load_last_plan()
prev_plan_text = summarize_last_plan_for_prompt(prev_plan) if prev_plan else "(이전 추천 없음)"

msg_has_type = any(t in user_msg for t in all_types)
msg_has_budget = parse_budget_won(user_msg) is not None
msg_has_new_signal = msg_has_type or msg_has_budget

if st.session_state.awaiting_followup and msg_has_new_signal:
    st.session_state.awaiting_followup = False
    st.session_state.followup_question = None

is_followup_turn = bool(st.session_state.awaiting_followup) and (st.session_state.last_plan is not None) and (not msg_has_new_signal)
show_cards_this_turn = not is_followup_turn

add_msg("user", user_msg)
with st.chat_message("user"):
    st.markdown(user_msg)

if is_followup_turn:
    follow_q = st.session_state.followup_question or "(추가 질문 없음)"
    prev_summary = summarize_last_plan_for_prompt(st.session_state.last_plan)

    llm = ChatOllama(model=OLLAMA_CHAT_MODEL)
    follow_prompt = ChatPromptTemplate.from_template(
        "너는 가전 렌탈 상담사야.\n\n"
        "[이전 추천 요약]\n{prev_summary}\n\n"
        "내가 이전에 사용자에게 던진 추가 질문:\n{follow_q}\n"
        "사용자의 답변:\n{user_answer}\n\n"
        "규칙:\n"
        "1) 이전 추천을 지우거나 새로 TOP3를 다시 만들지 마.\n"
        "2) 사용자 답변을 반영해서 '이전 추천'이 왜 적합한지 보강해.\n"
        "3) 링크는 반드시 아래 형식으로만:\n"
        "링크: [아정당 바로가기 →](URL)\n"
        "4) HTML 태그/코드블록 금지. 순수 텍스트만.\n\n"
        "출력:\n"
        "한줄 요약: ...\n"
        "추가 설명: ...\n"
    )

    raw_out = (follow_prompt | llm | StrOutputParser()).invoke(
        {"prev_summary": prev_summary, "follow_q": follow_q, "user_answer": user_msg}
    )
    out = sanitize_llm_output_100(raw_out)

    add_msg("assistant", out)
    with st.chat_message("assistant"):
        st.markdown(out)

    fq = extract_followup_question(out)
    st.session_state.followup_question = fq
    st.session_state.awaiting_followup = bool(fq)
    st.stop()

use_card_discount = bool(st.session_state.preset_use_card)

budget = parse_budget_won(user_msg)
if budget is None:
    budget = parse_budget_won(st.session_state.preset_budget_text)

types_from_msg = [t for t in all_types if t in user_msg]
if st.session_state.pending_types:
    used_types = st.session_state.pending_types
    st.session_state.pending_types = None
elif types_from_msg:
    used_types = types_from_msg
else:
    used_types = list(st.session_state.preset_types)

docs = []
if used_types:
    docs = _rag_search_by_type(user_msg, used_types, type_map, k_each=10)
    if not docs and _global_index_exists():
        docs = _rag_search_global(user_msg, k=18)
else:
    if _global_index_exists():
        docs = _rag_search_global(user_msg, k=24)

rag_context = _docs_to_context(docs)

if (not used_types) and (not docs):
    msg = (
        "지금 질문으로는 **관련 상품 근거(RAG)**를 충분히 찾지 못했어요.\n\n"
        "가전 카테고리를 명확히 말해주면 더 정확하게 추천할 수 있어요.\n"
        "예) `정수기 추천`, `정수기+TV 조합`, `월 3만원 제습기`"
    )
    add_msg("assistant", msg)
    with st.chat_message("assistant"):
        st.markdown(msg)
    st.stop()

if not used_types and not _global_index_exists():
    msg = "지금은 카테고리를 먼저 선택해야 추천할 수 있어요."
    add_msg("assistant", msg)
    with st.chat_message("assistant"):
        st.markdown(msg)
    st.stop()

names = []
for d in docs:
    if d.metadata and d.metadata.get("name"):
        names.append(d.metadata.get("name"))
names = list(dict.fromkeys(names))

df_rag = df[df["name"].isin(names)].copy() if names else df.copy()
if len(df_rag) == 0:
    df_rag = df.copy()

df_rag = apply_rule_filters(df_rag, user_msg)
df_rag = df_rag.drop(columns=["_blob"], errors="ignore")

final_types = used_types
df_filtered = _filter_df(df_rag, budget, final_types, use_card_discount)

combo = _top_combo(df_filtered, final_types, budget, use_card_discount, cand_per_type=20) if len(final_types) >= 2 else []
rec = _top_products(df_filtered, k=30)

price_basis = "카드할인가" if use_card_discount else "월요금(카드할인X)"

template_for_llm = ""
combo_rows_for_store = []
top_rows_for_store = []

if len(final_types) >= 2 and combo:
    template_for_llm = _combo_template_for_llm(combo)

    for c in combo:
        combo_rows_for_store.append(
            {
                "total": int(c.get("total", 0) or 0),
                "items": [
                    {
                        "service_type": it.get("service_type"),
                        "name": it.get("name"),
                        "eff_price": int(it.get("eff_price", 0) or 0),
                    }
                    for it in (c.get("items") or [])
                ],
            }
        )

    store_last_plan("combo", budget, final_types, use_card_discount, combo_rows_for_store, [])

    if show_cards_this_turn:
        with st.chat_message("assistant"):
            for i, r in enumerate(combo, 1):
                render_cards_components(f"조합 TOP {i} · 합계 {_fmt_won(r.get('total'))}", r.get("items", []))

elif len(final_types) >= 2 and not combo:
    min_possible = _combo_min_possible(df_rag, final_types, use_card_discount)
    warn = "현재 조건으로는 조합을 만들 수 없어요. 예산을 올리거나, 다른 제품군을 선택해보세요."
    if min_possible is not None and budget is not None and min_possible > budget:
        warn = f"현재 예산({_fmt_won(budget)})으로는 조합이 어려워요. 최소 {_fmt_won(min_possible)} 이상이면 가능해요."

    add_msg("assistant", warn)
    with st.chat_message("assistant"):
        st.markdown(warn)

    top3 = rec.head(3).to_dict(orient="records")
    template_for_llm = _single_template_for_llm(top3)

    for it in top3:
        top_rows_for_store.append(
            {
                "service_type": it.get("service_type"),
                "name": it.get("name"),
                "eff_price": int(it.get("eff_price", 0) or 0),
            }
        )
    store_last_plan("top", budget, final_types, use_card_discount, [], top_rows_for_store)

    if show_cards_this_turn and top3:
        with st.chat_message("assistant"):
            render_cards_components("추천 TOP 3", top3)

else:
    top3 = rec.head(3).to_dict(orient="records")
    if not top3:
        out = "조건에 맞는 후보가 없어요. 예산/가전을 바꿔보세요."
        add_msg("assistant", out)
        with st.chat_message("assistant"):
            st.markdown(out)
        st.session_state.awaiting_followup = False
        st.session_state.followup_question = None
        st.stop()

    template_for_llm = _single_template_for_llm(top3)

    for it in top3:
        top_rows_for_store.append(
            {
                "service_type": it.get("service_type"),
                "name": it.get("name"),
                "eff_price": int(it.get("eff_price", 0) or 0),
            }
        )
    store_last_plan("top", budget, final_types, use_card_discount, [], top_rows_for_store)

    if show_cards_this_turn and top3:
        with st.chat_message("assistant"):
            render_cards_components("추천 TOP 3", top3)

if "<" in rag_context or ">" in rag_context:
    rag_context = _clean_text(rag_context)
if "<" in template_for_llm or ">" in template_for_llm:
    template_for_llm = _clean_text(template_for_llm)

llm = ChatOllama(model=OLLAMA_CHAT_MODEL)
prompt = ChatPromptTemplate.from_template(
    "너는 가전 렌탈 상담사야.\n"
    "사용자 질문: {question}\n"
    "가격 기준: {price_basis}\n"
    "예산(월): {budget}\n"
    "요청 카테고리: {types}\n\n"
    "이전 추천 요약(있으면 참고):\n{prev_plan}\n\n"
    "[RAG 근거]\n{context}\n\n"
    "아래는 시스템이 만든 '추천 템플릿'이야.\n"
    "규칙:\n"
    "1) 제품명/가격/링크 텍스트는 절대 수정/삭제/요약하지 마.\n"
    "단, '링크:' 라인은 아래 형식으로만 출력해:\n"
    "링크: [아정당 바로가기 →](URL)\n"
    "2) 이유는 각 항목의 '이유:' 뒤에만 작성해.\n"
    "3) 이유는 괄호 없이 한 문장으로 작성해.\n"
    "4) 요청 카테고리가 2개 이상이면 모든 카테고리를 빠짐없이 추천/이유/링크까지 작성해.\n"
    "5) HTML 태그(<div>, <a> 등) / 코드블록(``` )은 절대 출력하지 마. 순수 텍스트만.\n\n"
    "[추천 템플릿]\n{template}\n\n"
    "출력 형식:\n"
    "한줄 요약: ...\n"
    "추천 결과:\n"
    "(템플릿 그대로 출력 + 이유만 채우기)\n"
)

raw_out = (prompt | llm | StrOutputParser()).invoke(
    {
        "question": user_msg,
        "price_basis": price_basis,
        "budget": f"{budget:,}원" if budget is not None else "미입력",
        "types": ", ".join(final_types) if final_types else "미확정",
        "prev_plan": prev_plan_text,
        "context": rag_context if rag_context else "(근거 없음)",
        "template": template_for_llm if template_for_llm else "(후보 없음)",
    }
)

out = sanitize_llm_output_100(raw_out)

add_msg("assistant", out)
with st.chat_message("assistant"):
    st.markdown(out)

fq = extract_followup_question(out)
st.session_state.followup_question = fq
st.session_state.awaiting_followup = bool(fq)
