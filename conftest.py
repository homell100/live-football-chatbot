"""Root-level pytest configuration.

Adds ingestion-worker/, rag-api/, and project root to sys.path
so that all test modules can import their source code.
"""

import sys
from pathlib import Path

_project_root = str(Path(__file__).resolve().parent)
_ingestion_root = str(Path(__file__).resolve().parent / "ingestion-worker")
_rag_api_root = str(Path(__file__).resolve().parent / "rag-api")

for p in [_project_root, _ingestion_root, _rag_api_root]:
    if p not in sys.path:
        sys.path.insert(0, p)
