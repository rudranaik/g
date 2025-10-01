import os
import json
import glob
import gzip
import pickle
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv, find_dotenv
from pypdf import PdfReader
import pandas as pd

# igraph is used to deserialize the saved graph
try:
    import igraph as ig
except Exception as e:
    ig = None

from fast_graphrag import GraphRAG
# from fast_graphrag._llm._llm_openai import OpenAIService

# ---------- Bootstrapping ----------
load_dotenv(find_dotenv(), override=True)
assert os.getenv("OPENAI_API_KEY"), "OPENAI_API_KEY missing. Add it to .env"

st.set_page_config(page_title="CV GraphRAG", layout="wide")
st.title("CV → Knowledge Graph Explorer")

with st.sidebar:
    st.header("Settings")
    model = st.text_input("OpenAI model (optional)", value=os.getenv("OPENAI_MODEL", ""))
    working_root = st.text_input(
        "Working dir (will be created if missing)",
        value=str("/Users/rudranaik/Documents/graphrag1/runs/cv_run2"),
    )
    disable_checkpoints = st.checkbox("Disable checkpoints (recommended)", value=True)
    rebuild = st.checkbox("Rebuild graph on upload", value=True)
    st.caption("Tip: Use a fresh working dir for each run.")

# Prepare working directory
Path(working_root).mkdir(parents=True, exist_ok=True)

# ---------- GraphRAG factory (cached) ----------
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

    gr = GraphRAG(**kwargs)
    return gr

grag = get_grag(working_root, model if model else None, disable_checkpoints)

# ---------- Helpers ----------
def extract_text(file) -> str:
    if file.name.lower().endswith(".txt"):
        return file.read().decode("utf-8", errors="ignore")
    elif file.name.lower().endswith(".pdf"):
        reader = PdfReader(file)
        pages = []
        for p in reader.pages:
            pages.append(p.extract_text() or "")
        return "\n".join(pages)
    return ""

@st.cache_data(show_spinner=False)
def load_igraph_graph(graph_path: str):
    """Load the igraph Graph from gzip+pickle file. Returns ig.Graph or None."""
    if ig is None:
        raise RuntimeError(
            "python-igraph is not installed. Install with:\n"
            "pip install igraph  # or python-igraph on some systems"
        )
    p = Path(graph_path)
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
        # Normalize relation/type
        rel = attrs.get("relation") or attrs.get("type") or "related_to"
        edges.append({"source": e.source, "target": e.target, "type": rel, **attrs})
    nodes_df = pd.DataFrame(nodes) if nodes else pd.DataFrame(columns=["id"])
    edges_df = pd.DataFrame(edges) if edges else pd.DataFrame(columns=["source", "target", "type"])
    # Normalize node columns: ensure 'name' and 'type' exist if available under other keys
    if "title" in nodes_df.columns and "name" not in nodes_df.columns:
        nodes_df = nodes_df.rename(columns={"title": "name"})
    if "label" in nodes_df.columns and "type" not in nodes_df.columns:
        nodes_df = nodes_df.rename(columns={"label": "type"})
    return nodes_df, edges_df

def make_pretty_edges(nodes_df: pd.DataFrame, edges_df: pd.DataFrame) -> pd.DataFrame:
    """Join edges to node names for readability: source_name → type → target_name."""
    if nodes_df.empty or edges_df.empty:
        return pd.DataFrame()
    # Build id -> name fallback to any text-like field
    name_col = "name"
    if name_col not in nodes_df.columns:
        for cand in ["title", "text", "value", "label_text"]:
            if cand in nodes_df.columns:
                name_col = cand
                break
    if name_col not in nodes_df.columns:
        # Create a synthetic name if truly nothing exists
        nodes_df = nodes_df.copy()
        nodes_df["name"] = nodes_df.get("id").astype(str)

    left = nodes_df[["id", name_col]].rename(columns={"id": "source", name_col: "source_name"})
    right = nodes_df[["id", name_col]].rename(columns={"id": "target", name_col: "target_name"})
    pretty = edges_df.merge(left, on="source", how="left").merge(right, on="target", how="left")

    # Order useful columns first
    ordered_cols = [c for c in ["source_name", "type", "target_name", "evidence", "score", "weight"] if c in pretty.columns]
    # Include any remaining attributes afterwards
    remaining = [c for c in pretty.columns if c not in ordered_cols]
    pretty = pretty[ordered_cols + remaining]
    return pretty

# ---------- File upload ----------
st.subheader("Upload CV")
uploaded = st.file_uploader("Upload a CV (.txt or .pdf)", type=["txt", "pdf"])

if uploaded:
    cv_text = extract_text(uploaded).strip()
    st.write(f"Characters extracted: {len(cv_text):,}")
    if not cv_text:
        st.error("Could not extract any text from the file.")
    else:
        if rebuild:
            with st.spinner("Indexing and building the graph..."):
                grag.insert(cv_text)
            st.success("Graph built.")

# ---------- Query ----------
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
    with_refs = st.checkbox("Return references", value=True)
with col2:
    run_btn = st.button("Run query")

if run_btn:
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

st.caption("Note: First query may be slower if the graph was just built.")

# ---------- Entities & Relationships (from igraph artifact) ----------
st.markdown("---")
st.header("Graph Data")
st.caption("Entities and relationships extracted during graph building (loaded from graph_igraph_data.pklz).")

graph_path = Path(working_root) / "graph_igraph_data.pklz"
reload_graph = st.button("Load / Refresh graph tables")

nodes_df, edges_df, pretty_edges = pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

if reload_graph or graph_path.exists():
    try:
        g = load_igraph_graph(str(graph_path))
        if g is None:
            st.info("Graph artifact not found yet. Build the graph first.")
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
        # Counts by type if available
        if "type" in nodes_df.columns:
            st.markdown("**Entity counts by type**")
            st.dataframe(nodes_df["type"].value_counts().rename_axis("type").reset_index(name="count"), use_container_width=True)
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
