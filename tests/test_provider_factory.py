"""
    Este archivo implementa las pruebas de la fábrica del cliente LLM (proveedor único:
    Ollama local).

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
from llm.factory import create_llm_client


def test_factory_uses_local_client(monkeypatch):
    class FakeOllama:
        pass
    monkeypatch.setattr("llm.factory.OllamaClient", FakeOllama)
    assert isinstance(create_llm_client(), FakeOllama)
