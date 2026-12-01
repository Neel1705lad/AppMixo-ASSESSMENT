#!/usr/bin/env python3
"""Executable script to trigger parsing, chunking, and Pinecone vector indexing."""

import argparse
import sys
from pathlib import Path

# Add src directory to pythonpath
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root / "src"))

from k8s_docs_qa.cli import run_index

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Index parsed documentation chunks into Pinecone.")
    parser.add_argument("--force", action="store_true", help="Force re-indexing of all pages")
    args = parser.parse_args()
    run_index(force=args.force)
