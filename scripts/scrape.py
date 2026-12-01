#!/usr/bin/env python3
"""Executable script to trigger the Kubernetes documentation scraper."""

import argparse
import sys
from pathlib import Path

# Add src directory to pythonpath
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root / "src"))

from k8s_docs_qa.cli import run_scrape

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Scrape Kubernetes documentation URLs.")
    parser.add_argument("--refresh", action="store_true", help="Force conditional request refresh")
    args = parser.parse_args()
    run_scrape(refresh=args.refresh)
