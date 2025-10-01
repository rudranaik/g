#!/usr/bin/env python3
"""
Fast GraphRAG Implementation
A streamlined version of GraphRAG for quick knowledge graph generation
"""

import pandas as pd
import networkx as nx
from pathlib import Path
import json
from typing import Dict, List, Optional
import re

class FastGraphRAG:
    def __init__(self, input_dir: str = "cv/input", output_dir: str = "cv/output"):
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def load_documents(self) -> pd.DataFrame:
        """Load documents from input directory"""
        doc_files = list(self.input_dir.glob("*.txt"))
        if not doc_files:
            raise FileNotFoundError(f"No text files found in {self.input_dir}")

        documents = []
        for file_path in doc_files:
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read()

            documents.append({
                'id': f"doc_{len(documents)}",
                'title': file_path.stem,
                'text': text,
                'text_unit_ids': [f"text_unit_{len(documents)}"]
            })

        return pd.DataFrame(documents)

    def extract_entities(self, documents: pd.DataFrame) -> pd.DataFrame:
        """Simple entity extraction using regex patterns"""
        entities = []

        # Common entity patterns
        name_pattern = r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b'
        org_pattern = r'\b[A-Z][A-Z&\s]+\b'
        skill_pattern = r'\b(Python|Java|JavaScript|React|Node|SQL|AWS|Docker|Kubernetes|Machine Learning|AI|Data Science)\b'

        entity_id = 0

        for _, doc in documents.iterrows():
            text = doc['text']

            # Extract names
            names = re.findall(name_pattern, text)
            for name in names[:5]:  # Limit to avoid duplicates
                if len(name.split()) >= 2:  # Must have first and last name
                    entities.append({
                        'id': f"entity_{entity_id}",
                        'name': name,
                        'type': 'PERSON',
                        'description': f"Person mentioned in {doc['title']}"
                    })
                    entity_id += 1

            # Extract organizations
            orgs = re.findall(org_pattern, text)
            for org in orgs[:3]:  # Limit organizations
                if len(org) > 3:  # Avoid short abbreviations
                    entities.append({
                        'id': f"entity_{entity_id}",
                        'name': org,
                        'type': 'ORGANIZATION',
                        'description': f"Organization mentioned in {doc['title']}"
                    })
                    entity_id += 1

            # Extract skills/technologies
            skills = re.findall(skill_pattern, text)
            for skill in set(skills):  # Remove duplicates
                entities.append({
                    'id': f"entity_{entity_id}",
                    'name': skill,
                    'type': 'SKILL',
                    'description': f"Technical skill mentioned in {doc['title']}"
                })
                entity_id += 1

        return pd.DataFrame(entities).drop_duplicates(subset=['name'])

    def extract_relationships(self, documents: pd.DataFrame, entities: pd.DataFrame) -> pd.DataFrame:
        """Extract relationships between entities"""
        relationships = []
        rel_id = 0

        entity_names = entities['name'].tolist()

        for _, doc in documents.iterrows():
            text = doc['text']

            # Find co-occurring entities in sentences
            sentences = re.split(r'[.!?]+', text)

            for sentence in sentences:
                found_entities = [name for name in entity_names if name in sentence]

                # Create relationships between co-occurring entities
                for i, entity1 in enumerate(found_entities):
                    for entity2 in found_entities[i+1:]:
                        relationships.append({
                            'id': f"rel_{rel_id}",
                            'source': entities[entities['name'] == entity1]['id'].iloc[0],
                            'target': entities[entities['name'] == entity2]['id'].iloc[0],
                            'description': f"Related through document: {doc['title']}",
                            'weight': 1.0
                        })
                        rel_id += 1

        return pd.DataFrame(relationships)

    def create_communities(self, entities: pd.DataFrame, relationships: pd.DataFrame) -> pd.DataFrame:
        """Create communities using simple clustering"""
        # Create network
        G = nx.Graph()

        # Add nodes
        for _, entity in entities.iterrows():
            G.add_node(entity['id'], name=entity['name'], type=entity['type'])

        # Add edges
        for _, rel in relationships.iterrows():
            G.add_edge(rel['source'], rel['target'], weight=rel['weight'])

        # Find communities using greedy modularity
        try:
            from networkx.algorithms.community import greedy_modularity_communities
            communities = list(greedy_modularity_communities(G))
        except:
            # Fallback: group by entity type
            communities = []
            for entity_type in entities['type'].unique():
                type_entities = entities[entities['type'] == entity_type]['id'].tolist()
                if type_entities:
                    communities.append(type_entities)

        # Convert to DataFrame
        community_data = []
        for i, community in enumerate(communities):
            community_data.append({
                'id': f"community_{i}",
                'entities': community,
                'size': len(community),
                'description': f"Community {i} with {len(community)} entities"
            })

        return pd.DataFrame(community_data)

    def save_results(self, documents: pd.DataFrame, entities: pd.DataFrame,
                    relationships: pd.DataFrame, communities: pd.DataFrame):
        """Save all results to output directory"""

        # Save DataFrames
        documents.to_parquet(self.output_dir / "documents.parquet")
        entities.to_parquet(self.output_dir / "entities.parquet")
        relationships.to_parquet(self.output_dir / "relationships.parquet")
        communities.to_parquet(self.output_dir / "communities.parquet")

        # Save stats
        stats = {
            'total_documents': len(documents),
            'total_entities': len(entities),
            'total_relationships': len(relationships),
            'total_communities': len(communities)
        }

        with open(self.output_dir / "stats.json", 'w') as f:
            json.dump(stats, f, indent=2)

        print(f"Results saved to {self.output_dir}")
        print(f"Stats: {stats}")

    def run(self):
        """Run the complete Fast GraphRAG pipeline"""
        print("🚀 Starting Fast GraphRAG pipeline...")

        # Load documents
        print("📄 Loading documents...")
        documents = self.load_documents()

        # Extract entities
        print("🏷️ Extracting entities...")
        entities = self.extract_entities(documents)

        # Extract relationships
        print("🔗 Extracting relationships...")
        relationships = self.extract_relationships(documents, entities)

        # Create communities
        print("👥 Creating communities...")
        communities = self.create_communities(entities, relationships)

        # Save results
        print("💾 Saving results...")
        self.save_results(documents, entities, relationships, communities)

        print("✅ Fast GraphRAG pipeline completed!")

if __name__ == "__main__":
    # Run Fast GraphRAG
    rag = FastGraphRAG()
    rag.run()