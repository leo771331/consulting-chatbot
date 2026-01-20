import os
import json
import hashlib
from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import OllamaEmbeddings


EMBED_MODEL = os.getenv("RAG_EMBED_MODEL", "nomic-embed-text")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
INDEX_ROOT = DATA_DIR / "faiss_index"
GLOBAL_DIR = INDEX_ROOT / "global"
BY_TYPE_DIR = INDEX_ROOT / "by_type"

MAP_FILE = BY_TYPE_DIR / "_type_map.json"


def _safe_text(x) -> str:
    if x is None:
        return ""
    s = str(x)
    if s.lower() == "nan":
        return ""
    return s.strip()


def _embeddings() -> OllamaEmbeddings:
    return OllamaEmbeddings(model=EMBED_MODEL)


def _has_index(dirpath: Path) -> bool:
    return (dirpath / "index.faiss").exists() and (dirpath / "index.pkl").exists()


def load_faiss(dirpath: Path) -> Optional[FAISS]:
    if not dirpath.exists():
        return None
    if not _has_index(dirpath):
        return None
    return FAISS.load_local(str(dirpath), _embeddings(), allow_dangerous_deserialization=True)


def build_faiss(docs: List[Document], dirpath: Path) -> FAISS:
    dirpath.mkdir(parents=True, exist_ok=True)
    vs = FAISS.from_documents(docs, _embeddings())
    vs.save_local(str(dirpath))
    return vs


def row_to_doc(row: pd.Series) -> Document:
    service_type = _safe_text(row.get("service_type"))
    name = _safe_text(row.get("name"))
    brand = _safe_text(row.get("brand"))
    model = _safe_text(row.get("modelName"))
    desc = _safe_text(row.get("description"))
    specs = _safe_text(row.get("specs"))
    url = _safe_text(row.get("url"))

    monthly_fee = row.get("monthly_fee")
    discount_fee = row.get("discount_fee")
    avg = row.get("average_score")
    review = row.get("review_count")

    text = "\n".join([
        f"카테고리: {service_type}",
        f"제품명: {name}",
        f"브랜드: {brand}",
        f"모델명: {model}",
        f"설명: {desc}",
        f"스펙: {specs}",
        f"월요금: {monthly_fee}",
        f"카드할인가: {discount_fee}",
        f"평점: {avg}",
        f"리뷰수: {review}",
        f"링크: {url}",
    ]).strip()

    meta = {
        "service_type": service_type,
        "name": name,
        "brand": brand,
        "modelName": model,
        "url": url,
    }
    return Document(page_content=text, metadata=meta)


def _load_type_map() -> dict:
    if MAP_FILE.exists():
        try:
            return json.loads(MAP_FILE.read_text(encoding="utf-8"))
        except:
            return {}
    return {}


def _save_type_map(m: dict) -> None:
    MAP_FILE.parent.mkdir(parents=True, exist_ok=True)
    MAP_FILE.write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")


def _type_dirname(service_type: str) -> str:
    s = _safe_text(service_type)
    h = hashlib.md5(s.encode("utf-8")).hexdigest()[:10]
    return f"type_{h}"


def build_or_load_global(df: pd.DataFrame) -> FAISS:
    GLOBAL_DIR.mkdir(parents=True, exist_ok=True)
    vs = load_faiss(GLOBAL_DIR)
    if vs is not None:
        return vs
    docs = [row_to_doc(r) for _, r in df.iterrows()]
    return build_faiss(docs, GLOBAL_DIR)


def build_or_load_by_type(df: pd.DataFrame, service_type: str) -> FAISS:
    BY_TYPE_DIR.mkdir(parents=True, exist_ok=True)

    m = _load_type_map()
    dname = m.get(service_type)
    if not dname:
        dname = _type_dirname(service_type)
        m[service_type] = dname
        _save_type_map(m)

    t_dir = BY_TYPE_DIR / dname

    vs = load_faiss(t_dir)
    if vs is not None:
        return vs

    sub = df[df["service_type"] == service_type].copy()
    docs = [row_to_doc(r) for _, r in sub.iterrows()]
    return build_faiss(docs, t_dir)


def build_all_by_type(df: pd.DataFrame) -> None:
    types = sorted(df["service_type"].dropna().unique().tolist())

    m = _load_type_map()
    changed = False
    for t in types:
        if t not in m:
            m[t] = _type_dirname(t)
            changed = True
    if changed:
        _save_type_map(m)

    for t in types:
        t_dir = BY_TYPE_DIR / m[t]
        if _has_index(t_dir):
            continue
        rows = len(df[df["service_type"] == t])
        print(f"[RAG] build by_type: {t}  (rows={rows}) -> {t_dir.name}")
        build_or_load_by_type(df, t)


def infer_types_from_text(text: str, all_types: List[str]) -> List[str]:
    if not text:
        return []
    return [t for t in all_types if t and (t in text)]


def k_policy(used_types: List[str]) -> int:
    if not used_types:
        return 10
    if len(used_types) >= 2:
        return 22
    return 16


def rag_search_router(
    df: pd.DataFrame,
    global_vs: FAISS,
    query: str,
    all_types: List[str],
    selected_types: Optional[List[str]] = None,
) -> Tuple[List[Document], List[str], int, str]:
    selected_types = selected_types or []
    inferred = infer_types_from_text(query, all_types)

    used_types = selected_types[:] if selected_types else inferred
    used_types = list(dict.fromkeys([t for t in used_types if t in all_types]))

    if used_types:
        k = k_policy(used_types)
        docs: List[Document] = []
        per_k = max(8, k // len(used_types))
        for t in used_types:
            vs = build_or_load_by_type(df, t)
            docs.extend(vs.similarity_search(query, k=per_k))
        return docs, used_types, k, "by_type"

    k = k_policy([])
    docs = global_vs.similarity_search(query, k=k)
    return docs, [], k, "global"


def docs_to_context(docs: List[Document], max_chars: int = 2500) -> str:
    out = []
    total = 0
    for d in docs:
        s = (d.page_content or "").strip()
        if not s:
            continue
        if total + len(s) > max_chars:
            break
        out.append(s)
        total += len(s)
    return "\n\n".join(out)


if __name__ == "__main__":
    from utils.recommender import load_products

    df = load_products()
    print(f"[RAG] INDEX_ROOT: {INDEX_ROOT}")
    print(f"[RAG] rows: {len(df)}")

    print("[RAG] build/load global ...")
    build_or_load_global(df)
    print("[RAG] global ready:", _has_index(GLOBAL_DIR))

    print("[RAG] build by_type (missing only) ...")
    build_all_by_type(df)

    print("[RAG] done. by_type dir:", BY_TYPE_DIR)
    print("[RAG] map file:", MAP_FILE)
