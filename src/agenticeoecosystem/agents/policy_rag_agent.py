"""SEF policy RAG, answered by EVE.

Imports the `policy_rag` package from the SEF repository
(`../sef/services/policy_rag`, not a declared dependency: install it with
`uv pip install -e ../sef/services/policy_rag`, again after a plain `uv sync`) and
binds its `PolicyQAAgent` to the EVE endpoint configured in `.env`
(EVE_ENDPOINT / EVE_USERNAME / EVE_PASSWORD).

Environment overrides:
    POLICY_RAG_MODEL     model id (default: MAIN_MODEL_NAME, then "EVE-Instruct")
    POLICY_RAG_PROVIDER  provider for get_openai_client (default: "eve")
    SEF_DATA_DIR         SEF data directory holding policies/qdrant (default: the SEF repo's data/)

The index is opened in Qdrant local mode, which allows a single process per
storage folder: stop the SEF `policy-rag serve` MCP server while this app runs.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from policy_rag.catalogue import PolicyCatalogue
from policy_rag.config import PipelineConfig
from policy_rag.qa import PolicyAnswer, PolicyQAAgent, QAConfig
from policy_rag.search import PolicySearchEngine, SearchFilters

from agenticeoecosystem.config.credentials import get_openai_client
from agenticeoecosystem.definitions import ROOT_DIR

load_dotenv(dotenv_path=ROOT_DIR / ".env")
logger = logging.getLogger(__name__)

__all__ = [
    "PolicyAnswer",
    "SearchFilters",
    "ask_policies",
    "get_policy_catalogue",
    "get_policy_qa_agent",
    "policy_pdf_dir",
]


@lru_cache(maxsize=1)
def _pipeline_config() -> PipelineConfig:
    return PipelineConfig.from_env()


@lru_cache(maxsize=1)
def get_policy_qa_agent() -> PolicyQAAgent:
    """Process-wide agent: one search engine (models + Qdrant store) and one EVE client."""
    config = _pipeline_config()
    if not config.qdrant_path.exists():
        raise FileNotFoundError(
            f"Policy index not found at {config.qdrant_path}. Build it in the SEF repo with "
            "`cd services/policy_rag && uv run policy-rag ingest`, or set SEF_DATA_DIR."
        )
    model = os.getenv("POLICY_RAG_MODEL") or os.getenv("MAIN_MODEL_NAME") or "EVE-Instruct"
    provider = os.getenv("POLICY_RAG_PROVIDER", "eve")
    logger.info("Policy RAG: index=%s model=%s provider=%s", config.qdrant_path, model, provider)
    return PolicyQAAgent(
        engine=PolicySearchEngine(config),
        client=get_openai_client(provider=provider),
        config=QAConfig(model=model),
    )


def policy_pdf_dir() -> Path:
    """Folder holding the policy PDFs (<ID>.pdf), served by the Gradio app for citations."""
    return _pipeline_config().pdf_dir


@lru_cache(maxsize=1)
def get_policy_catalogue() -> PolicyCatalogue:
    return PolicyCatalogue.from_excel(_pipeline_config().catalogue_path)


def ask_policies(question: str, filters: SearchFilters | None = None) -> PolicyAnswer:
    """One-shot question to EVE grounded on the SEF policy corpus."""
    return get_policy_qa_agent().answer(question, filters=filters)


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO)
    result = ask_policies(" ".join(sys.argv[1:]) or "Which EU policies mention flood mapping?")
    print(result.text, "\n\nSources:")
    for i, hit in enumerate(result.hits, start=1):
        p = hit.payload
        print(f"[{i}] {p['title']} (ID {p['policy_id']}) {p.get('document_url', '')}")
