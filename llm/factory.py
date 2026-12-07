"""
@file llm/factory.py
@brief Factory for the LLM client.

CompAI uses a single provider (local Ollama). The interface, the CLI and
the evaluator create the client here, so they do not depend on the
concrete class.

@authors
Alvin Rivera Fantauzzi
ID: S01539354
Danyael Quiñones Díaz
ID: S01405974
Jovan Medina Canals
ID: S01536054
Yean G. Bobet Torres
ID: S01539279
"""
from llm.ollama_client import OllamaClient


def create_llm_client():
    """
    @brief Create the Ollama client.

    The client reads its settings from .env (see .env.example).

    @return A new OllamaClient.
    """
    return OllamaClient()
