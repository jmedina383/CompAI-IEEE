"""
    Este archivo implementa las pruebas del cliente Ollama con respuestas HTTP simuladas,
    sin servidor real.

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
from io import BytesIO
import json
from urllib.error import HTTPError, URLError

import pytest

from llm.ollama_client import OllamaClient


def new_client(monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL", "qwen3:4b-q4_K_M")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    monkeypatch.setenv("OLLAMA_TIMEOUT_SECONDS", "12")
    monkeypatch.setenv("OLLAMA_MAX_OUTPUT_TOKENS", "128")
    monkeypatch.setenv("OLLAMA_CONTEXT_LENGTH", "1024")
    return OllamaClient()


def fake_response(data):
    return BytesIO(json.dumps(data).encode("utf-8"))


def test_ollama_chat_uses_expected_http_api(monkeypatch):
    client = new_client(monkeypatch)
    calls = []

    def fake_urlopen(request, timeout):
        calls.append((request, timeout))
        return fake_response({"message": {"role": "assistant", "content": "Hola, ¿cómo estás?"}})

    monkeypatch.setattr("llm.ollama_client.urlopen", fake_urlopen)
    response = client.generate(
        [{"role": "user", "content": "Mensaje anterior"}], "Hola"
    )
    assert response == "Hola, ¿cómo estás?"
    request, timeout = calls[0]
    assert request.full_url == "http://127.0.0.1:11434/api/chat"
    assert request.get_method() == "POST"
    assert timeout == 12
    body = json.loads(request.data)
    assert body["model"] == "qwen3:4b-q4_K_M"
    assert body["stream"] is False
    assert body["think"] is False
    assert body["messages"][0]["role"] == "system"
    assert body["messages"][-1] == {"role": "user", "content": "Hola"}
    assert body["options"]["num_predict"] == 128
    assert body["options"]["num_ctx"] == 1024
    assert client.last_latency_seconds is not None


def test_ollama_uses_only_recent_context(monkeypatch):
    client = new_client(monkeypatch)
    sent = []

    def fake_urlopen(request, timeout):
        sent.append(json.loads(request.data))
        return fake_response({"message": {"content": "Respuesta."}})

    monkeypatch.setattr("llm.ollama_client.urlopen", fake_urlopen)
    history = [{"role": "user", "content": str(i)} for i in range(20)]
    client.generate(history, "Ahora")
    contents = sent[0]["messages"]
    assert len(contents) == 14  # system + 12 recientes + nuevo usuario
    assert contents[1]["content"] == "8"
    assert contents[-1]["content"] == "Ahora"


def test_ollama_offline_error_is_actionable(monkeypatch):
    client = new_client(monkeypatch)
    def fake_urlopen(request, timeout):
        raise URLError("Connection refused")
    monkeypatch.setattr("llm.ollama_client.urlopen", fake_urlopen)
    with pytest.raises(ConnectionError, match="No se pudo conectar a Ollama"):
        client.generate([], "Hola")


def test_ollama_missing_model_suggests_pull(monkeypatch):
    client = new_client(monkeypatch)
    def fake_urlopen(request, timeout):
        raise HTTPError(request.full_url, 404, "Not Found", {}, None)
    monkeypatch.setattr("llm.ollama_client.urlopen", fake_urlopen)
    with pytest.raises(RuntimeError, match="ollama pull qwen3:4b-q4_K_M"):
        client.generate([], "Hola")


def test_ollama_empty_response_raises(monkeypatch):
    client = new_client(monkeypatch)
    monkeypatch.setattr(
        "llm.ollama_client.urlopen",
        lambda request, timeout: fake_response({"message": {"content": " "}}),
    )
    with pytest.raises(RuntimeError, match="respuesta vacía"):
        client.generate([], "Hola")


def test_ollama_tags_check(monkeypatch):
    client = new_client(monkeypatch)
    monkeypatch.setattr(
        "llm.ollama_client.urlopen",
        lambda request, timeout: fake_response({
            "models": [
                {"name": "qwen3:4b-q4_K_M"},
                {"name": "gemma3:4b"},
            ]
        }),
    )
    assert client.available_models() == ["qwen3:4b-q4_K_M", "gemma3:4b"]


def test_invalid_timeout_is_rejected(monkeypatch):
    monkeypatch.setenv("OLLAMA_TIMEOUT_SECONDS", "0")
    with pytest.raises(ValueError, match="entero positivo"):
        OllamaClient()
