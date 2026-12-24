"""Retriever adapters. The API depends only on the contract Retriever protocol."""

from __future__ import annotations

from issuesense.retrieval.bm25 import BM25Retriever

__all__ = ["BM25Retriever"]
