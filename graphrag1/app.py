#!/usr/bin/env python3
"""
GraphRAG Application
A web interface for GraphRAG (Graph Retrieval-Augmented Generation)
"""

import streamlit as st
import pandas as pd
import json
from pathlib import Path
import sys

# Add current directory to path for imports
sys.path.append(str(Path(__file__).parent))

def main():
    st.set_page_config(
        page_title="GraphRAG Explorer",
        page_icon="🕸️",
        layout="wide"
    )

    st.title("🕸️ GraphRAG Explorer")
    st.markdown("Explore knowledge graphs generated from documents using GraphRAG")

    # Sidebar for configuration
    with st.sidebar:
        st.header("Configuration")

        # Check if cv directory exists
        cv_path = Path("cv")
        if cv_path.exists():
            st.success("✅ CV analysis directory found")

            # Show available data
            output_path = cv_path / "output"
            if output_path.exists():
                st.subheader("Available Data:")

                # Documents
                doc_file = output_path / "documents.parquet"
                if doc_file.exists():
                    st.write(f"📄 Documents: {pd.read_parquet(doc_file).shape[0]} records")

                # Entities
                ent_file = output_path / "entities.parquet"
                if ent_file.exists():
                    st.write(f"🏷️ Entities: {pd.read_parquet(ent_file).shape[0]} records")

                # Relationships
                rel_file = output_path / "relationships.parquet"
                if rel_file.exists():
                    st.write(f"🔗 Relationships: {pd.read_parquet(rel_file).shape[0]} records")

                # Communities
                comm_file = output_path / "communities.parquet"
                if comm_file.exists():
                    st.write(f"👥 Communities: {pd.read_parquet(comm_file).shape[0]} records")
        else:
            st.error("❌ CV analysis directory not found")
            st.info("Run the GraphRAG pipeline first to generate analysis data")

    # Main content area
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview", "📄 Documents", "🏷️ Entities", "🔗 Relationships"])

    with tab1:
        st.header("Overview")
        st.markdown("""
        This application allows you to explore knowledge graphs generated from documents using GraphRAG.

        GraphRAG extracts structured knowledge from unstructured text by:
        1. **Entity Extraction**: Identifying key entities (people, organizations, concepts)
        2. **Relationship Mapping**: Discovering connections between entities
        3. **Community Detection**: Finding clusters of related concepts
        4. **Question Answering**: Providing context-aware responses
        """)

        if cv_path.exists() and (cv_path / "output").exists():
            # Show stats
            stats_file = cv_path / "output" / "stats.json"
            if stats_file.exists():
                with open(stats_file, 'r') as f:
                    stats = json.load(f)

                col1, col2, col3, col4 = st.columns(4)

                with col1:
                    st.metric("Total Entities", stats.get('total_entities', 0))

                with col2:
                    st.metric("Total Relationships", stats.get('total_relationships', 0))

                with col3:
                    st.metric("Total Communities", stats.get('total_communities', 0))

                with col4:
                    st.metric("Total Documents", stats.get('total_documents', 1))

    with tab2:
        st.header("Documents")
        if cv_path.exists() and (cv_path / "output" / "documents.parquet").exists():
            df = pd.read_parquet(cv_path / "output" / "documents.parquet")
            st.dataframe(df, use_container_width=True)

            # Show document text
            if len(df) > 0:
                doc_id = st.selectbox("Select document to view:", df['id'].tolist())
                selected_doc = df[df['id'] == doc_id].iloc[0]
                st.text_area("Document Text:", selected_doc['text'], height=300)
        else:
            st.info("No document data available. Run GraphRAG analysis first.")

    with tab3:
        st.header("Entities")
        if cv_path.exists() and (cv_path / "output" / "entities.parquet").exists():
            df = pd.read_parquet(cv_path / "output" / "entities.parquet")
            st.dataframe(df, use_container_width=True)
        else:
            st.info("No entity data available. Run GraphRAG analysis first.")

    with tab4:
        st.header("Relationships")
        if cv_path.exists() and (cv_path / "output" / "relationships.parquet").exists():
            df = pd.read_parquet(cv_path / "output" / "relationships.parquet")
            st.dataframe(df, use_container_width=True)
        else:
            st.info("No relationship data available. Run GraphRAG analysis first.")

if __name__ == "__main__":
    main()