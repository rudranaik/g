import os
import json
import gzip
import pickle
from io import BytesIO
from pathlib import Path
from datetime import datetime
from typing import Tuple, List

import streamlit as st
from dotenv import load_dotenv, find_dotenv
from pypdf import PdfReader
import pandas as pd

# igraph is used to deserialize the saved graph
try:
    import igraph as ig
except Exception:
    ig = None

from fast_graphrag import GraphRAG
# from fast_graphrag._llm._llm_openai import OpenAIService


# =========================
# Bootstrapping
# =========================
load_dotenv(find_dotenv(), override=True)
assert os.getenv("OPENAI_API_KEY"), "OPENAI_API_KEY missing. Add it to .env"

st.set_page_config(page_title="CV GraphRAG", layout="wide")
st.title("CV → Knowledge Graph Explorer")


# =========================
# Helpers
# =========================
def slugify(text: str) -> str:
    out = "".join(ch if ch.isalnum() or ch in ("-", "_") else "-" for ch in text.lower().strip())
    while "--" in out:
        out = out.replace("--", "-")
    return out.strip("-_") or "profile"

def ensure_dirs(*paths: Path):
    for p in paths:
        p.mkdir(parents=True, exist_ok=True)

def list_runs(profile_root: Path) -> List[str]:
    runs_dir = profile_root / "runs"
    if not runs_dir.exists():
        return []
    return sorted([d.name for d in runs_dir.iterdir() if d.is_dir() and d.name.startswith("run-")])

def new_run_root(profile_root: Path) -> Path:
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    rr = profile_root / "runs" / f"run-{ts}"
    ensure_dirs(rr / "sources")
    return rr

def extract_text_from_bytes(filename: str, data: bytes) -> str:
    """Extracts text from a .txt or .pdf file given bytes."""
    name = filename.lower()
    if name.endswith(".txt"):
        try:
            return data.decode("utf-8", errors="ignore")
        except Exception:
            return ""
    elif name.endswith(".pdf"):
        try:
            reader = PdfReader(BytesIO(data))
            pages = []
            for p in reader.pages:
                pages.append(p.extract_text() or "")
            return "\n".join(pages)
        except Exception:
            return ""
    return ""

def concat_with_separators(extracted: List[Tuple[str, str]]) -> str:
    """[(filename, text)] -> combined string with clear file boundaries."""
    parts = []
    for fname, text in extracted:
        parts.append(f"\n\n===== SOURCE: {fname} =====\n\n{text.strip()}\n")
    return "\n".join(parts).strip()

def persist_sources(dst_dir: Path, files) -> List[Tuple[str, bytes]]:
    """Save uploaded files under dst_dir and return [(filename, bytes)]."""
    saved = []
    ensure_dirs(dst_dir)
    for f in files:
        raw = f.read()  # bytes
        (dst_dir / f.name).write_bytes(raw)
        saved.append((f.name, raw))
    # Manifest for provenance
    manifest = [{"filename": name, "bytes": len(b)} for name, b in saved]
    (dst_dir / "file_manifest.json").write_text(json.dumps(manifest, indent=2))
    return saved


# =========================
# Sidebar: Settings
# =========================
with st.sidebar:
    st.header("Settings")

    base_runs_root = st.text_input(
        "Base runs root (parent folder)",
        value=str("/Users/rudranaik/Documents/graphrag1/runs"),
    ).strip()

    candidate_name = st.text_input("Candidate Name (used for folder)", value="John Doe").strip()
    model = st.text_input("OpenAI model (optional override)", value=os.getenv("OPENAI_MODEL", ""))

    disable_checkpoints = st.checkbox("Disable checkpoints (recommended)", value=True)
    rebuild = st.checkbox("Rebuild graph on upload / index", value=True)
    st.caption("Tip: GraphRAG working dir is stable per candidate; sources are versioned per run.")

# =========================
# Session State: Stable Paths
# =========================
# Profile root (stable per candidate)
profile_root = Path(base_runs_root) / slugify(candidate_name)
grag_working_dir = profile_root / "grag"
ensure_dirs(profile_root, grag_working_dir, profile_root / "runs")

# Initialize session state keys once
if "profile_root" not in st.session_state:
    st.session_state.profile_root = profile_root

if "grag_working_dir" not in st.session_state:
    st.session_state.grag_working_dir = grag_working_dir

# When candidate/base changes, refresh the session-stored paths
if st.session_state.profile_root != profile_root:
    st.session_state.profile_root = profile_root
    st.session_state.grag_working_dir = grag_working_dir

# UI info
st.info(
    f"Profile root: {st.session_state.profile_root}\n\n"
    f"• GraphRAG working dir (stable): {st.session_state.grag_working_dir}\n"
    f"• Runs dir: {st.session_state.profile_root / 'runs'}"
)


# =========================
# GraphRAG factory (cached by stable working_dir)
# =========================
@st.cache_resource(show_spinner=False)
def get_grag(working_dir: str, model_name: str | None, disable_ckpt: bool) -> GraphRAG:
    kwargs = dict(
        working_dir=working_dir,
        domain="Analyze this CV & Interview transcripts - identify strengths, weaknesses, and evidences.",
        example_queries="\n".join([
            "Summarize the candidate's experience chronologically.",
            "List companies, roles, time periods.",
            "Key problem-solving strengths with examples.",
            "Gaps or areas to improve.",
            "Interview probes to elicit STAR answers.",
        ]),
        entity_types=["Person", "Company", "Role", "Skill", "Project", "TimePeriod", "Outcome", "Location", "Date"],
    )
    if disable_ckpt:
        kwargs["n_checkpoints"] = 0

    # If you want to force a model explicitly in code:
    # if model_name:
    #     kwargs["llm_service"] = OpenAIService(model=model_name)

    return GraphRAG(**kwargs)

grag = get_grag(str(st.session_state.grag_working_dir), model if model else None, disable_checkpoints)


# =========================
# Upload & Index
# =========================
st.subheader("Upload CV(s) and Interview Transcript(s)")

uploaded_files = st.file_uploader(
    "Upload one or more files (.txt or .pdf)",
    type=["txt", "pdf"],
    accept_multiple_files=True
)

# Existing runs to browse / select
existing_runs = list_runs(st.session_state.profile_root)
with st.expander("Existing runs in this profile", expanded=False):
    if existing_runs:
        st.write("\n".join(existing_runs))
    else:
        st.write("No runs yet.")

# Let user optionally select a run to inspect sources (won’t affect GraphRAG working dir)
selected_run = st.selectbox(
    "Select a run to view its sources (optional):",
    options=["(none)"] + existing_runs,
    index=0
)

if selected_run != "(none)":
    rr = st.session_state.profile_root / "runs" / selected_run
    manifest_path = rr / "sources" / "file_manifest.json"
    if manifest_path.exists():
        st.caption(f"Selected run: {rr}")
        st.code(manifest_path.read_text()[:4000], language="json")
    else:
        st.info("No manifest found for that run yet.")

# Action buttons
colu1, colu2 = st.columns([1,1], gap="small")
with colu1:
    index_btn = st.button("Index uploaded files", use_container_width=True)
with colu2:
    just_save_btn = st.button("Save files (don’t index)", use_container_width=True)

if (index_btn or just_save_btn) and not uploaded_files:
    st.error("Please upload at least one file first.")

if uploaded_files and (index_btn or just_save_btn):
    # Create a new run root ONLY now (not on every rerun)
    run_root = new_run_root(st.session_state.profile_root)
    sources_dir = run_root / "sources"

    with st.spinner("Saving files..."):
        saved_files = persist_sources(sources_dir, uploaded_files)

    # Extract text from each saved file so we use the exact persisted bytes
    extracted_pairs = []
    for fname, data in saved_files:
        text = extract_text_from_bytes(fname, data)
        extracted_pairs.append((fname, text))
    total_chars = sum(len(t) for _, t in extracted_pairs)

    st.success(f"Saved {len(saved_files)} file(s) to {sources_dir}. Total characters extracted: {total_chars:,}")

    # Write a combined text for provenance/debug
    combined_text = concat_with_separators(extracted_pairs)
    (sources_dir / "_combined.txt").write_text(combined_text)

    # Index now if requested (GraphRAG working dir is stable per candidate)
    if index_btn and rebuild:
        with st.spinner("Indexing and building the graph..."):
            grag.insert(combined_text)
        st.success(f"Graph built/updated from uploaded files into {st.session_state.grag_working_dir}.")


# =========================
# Query
# =========================
st.header("Here we go!")
st.subheader("Ask the graph")

prompt = st.text_area(
    "Your question",
    value=(
        "What are some specific questions (10-15) that can be asked to the candidate to "
        "understand their experience better? The goal is to elicit a STAR-formatted answer"
        " without making that explicit. Pick lines/items from the CV and drill deeper. "
        "Make sure questions have 2 line gaps between them. "
        "You have access to their CV and some interview transcripts."
    ),
    height=160,
)

col1, col2 = st.columns([1,1])
with col1:
    with_refs = st.checkbox("Return references (if available)", value=True)
with col2:
    run_query_btn = st.button("Run query")

if run_query_btn:
    with st.spinner("Running query..."):
        ans = grag.query(prompt)

    if isinstance(ans, str):
        st.markdown("### Response")
        st.write(ans)
    else:
        response_text = getattr(ans, "response", None) or str(ans)
        st.markdown("### Response")
        st.write(response_text)

        if with_refs:
            refs = getattr(ans, "references", None)
            if refs:
                st.markdown("### References")
                st.json(refs)
            else:
                st.info("No references available from this run.")

st.caption("Note: First query after (re)indexing can take longer.")


# =========================
# Entities & Relationships (from igraph artifact)
# =========================
st.markdown("---")
st.header("Graph Data")
st.caption("Entities and relationships extracted during graph building (loaded from graph_igraph_data.pklz).")

graph_path = st.session_state.grag_working_dir / "graph_igraph_data.pklz"
reload_graph = st.button("Load / Refresh graph tables")

nodes_df, edges_df, pretty_edges = pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

@st.cache_data(show_spinner=False)
def load_igraph_graph(graph_path_str: str):
    """Load the igraph Graph from gzip+pickle file. Returns ig.Graph or None."""
    if ig is None:
        raise RuntimeError(
            "python-igraph is not installed. Install with:\n"
            "pip install igraph  # or python-igraph on some systems"
        )
    p = Path(graph_path_str)
    if not p.exists():
        return None
    with gzip.open(p, "rb") as f:
        g = pickle.load(f)
    if not isinstance(g, ig.Graph):
        raise RuntimeError("Loaded object is not an igraph.Graph")
    return g

def igraph_to_dfs(g):
    """Convert igraph graph to (nodes_df, edges_df) with normalized columns."""
    nodes = []
    for v in g.vs:
        attrs = v.attributes()
        nodes.append({**attrs, "id": v.index})
    edges = []
    for e in g.es:
        attrs = e.attributes()
        rel = attrs.get("relation") or attrs.get("type") or "related_to"
        edges.append({"source": e.source, "target": e.target, "type": rel, **attrs})
    nodes_df = pd.DataFrame(nodes) if nodes else pd.DataFrame(columns=["id"])
    edges_df = pd.DataFrame(edges) if edges else pd.DataFrame(columns=["source", "target", "type"])
    # Normalize node columns
    if "title" in nodes_df.columns and "name" not in nodes_df.columns:
        nodes_df = nodes_df.rename(columns={"title": "name"})
    if "label" in nodes_df.columns and "type" not in nodes_df.columns:
        nodes_df = nodes_df.rename(columns={"label": "type"})
    return nodes_df, edges_df

def make_pretty_edges(nodes_df: pd.DataFrame, edges_df: pd.DataFrame) -> pd.DataFrame:
    """Join edges to node names for readability: source_name → type → target_name."""
    if nodes_df.empty or edges_df.empty:
        return pd.DataFrame()

    name_col = "name"
    if name_col not in nodes_df.columns:
        for cand in ["title", "text", "value", "label_text"]:
            if cand in nodes_df.columns:
                name_col = cand
                break
    if name_col not in nodes_df.columns:
        nodes_df = nodes_df.copy()
        nodes_df["name"] = nodes_df.get("id").astype(str)
        name_col = "name"

    left = nodes_df[["id", name_col]].rename(columns={"id": "source", name_col: "source_name"})
    right = nodes_df[["id", name_col]].rename(columns={"id": "target", name_col: "target_name"})
    pretty = edges_df.merge(left, on="source", how="left").merge(right, on="target", how="left")

    ordered_cols = [c for c in ["source_name", "type", "target_name", "evidence", "score", "weight"] if c in pretty.columns]
    remaining = [c for c in pretty.columns if c not in ordered_cols]
    pretty = pretty[ordered_cols + remaining]
    return pretty

if reload_graph or graph_path.exists():
    try:
        g = load_igraph_graph(str(graph_path))
        if g is None:
            st.info("Graph artifact not found yet. Build the graph first (index some files).")
        else:
            nodes_df, edges_df = igraph_to_dfs(g)
            pretty_edges = make_pretty_edges(nodes_df, edges_df)
    except Exception as e:
        st.error(f"Failed to load graph: {e}")

tabs = st.tabs(["Entities", "Relationships", "Readable (name → relation → name)"])

with tabs[0]:
    if not nodes_df.empty:
        preview_cols = [c for c in ["id", "name", "type", "source", "doc_id"] if c in nodes_df.columns]
        if not preview_cols:
            preview_cols = nodes_df.columns.tolist()[:8]
        st.subheader("Entities")
        st.dataframe(nodes_df[preview_cols], use_container_width=True, hide_index=True)
        with st.expander("Show full entity table"):
            st.dataframe(nodes_df, use_container_width=True)
        if "type" in nodes_df.columns:
            st.markdown("**Entity counts by type**")
            st.dataframe(
                nodes_df["type"].value_counts().rename_axis("type").reset_index(name="count"),
                use_container_width=True
            )
    else:
        st.info("No entities to show yet.")

with tabs[1]:
    if not edges_df.empty:
        preview_cols = [c for c in ["source", "type", "target", "weight", "score", "evidence"] if c in edges_df.columns]
        if not preview_cols:
            preview_cols = edges_df.columns.tolist()[:8]
        st.subheader("Relationships")
        st.dataframe(edges_df[preview_cols], use_container_width=True, hide_index=True)
        with st.expander("Show full relationships table"):
            st.dataframe(edges_df, use_container_width=True)
    else:
        st.info("No relationships to show yet.")

with tabs[2]:
    if not pretty_edges.empty:
        st.subheader("Readable relationships")
        st.dataframe(pretty_edges.head(500), use_container_width=True, hide_index=True)
        st.caption("Showing up to 500 rows. Use the download button (⋮) on the table to export as CSV.")
    else:
        st.info("No readable join available (missing names or edges).")

# ---------- Friendly hint if igraph is missing ----------
if ig is None:
    st.warning(
        "python-igraph is not installed. Install it with:\n"
        "  pip install igraph\n"
        "On some systems you may need system deps. See igraph docs if installation fails."
    )
