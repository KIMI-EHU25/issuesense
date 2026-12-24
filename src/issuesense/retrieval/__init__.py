"""Retriever adapters. The API depends only on the contract ``Retriever`` protocol.

The dense and hybrid retrievers need the optional model libraries, so they are
imported only where they are used.
"""

from __future__ import annotations

from issuesense.retrieval.bm25 import BM25Retriever

__all__ = ["BM25Retriever"]
