"""
    Este archivo implementa las pruebas de la compuerta del protocolo A0: el gestor
    respeta allow_llm y el prompt de generación viene del protocolo.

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
from dataclasses import replace
from io import BytesIO
import json

from conversation.manager import FALLBACK_MESSAGE, ConversationManager
from conversation.session import ChatSession
from core.engine import process_message
from llm.ollama_client import OllamaClient
from safety.protocols import get_protocol


class CountingLLM:
    def __init__(self):
        self.generate_calls = 0

    def interpret(self, messages, schema):
        return json.dumps({"self_harm": "none", "subject": "self", "temporal_context": "current",
                           "negated": False, "figurative": False, "harm_others": False,
                           "medical_emergency": False, "distress": "none", "confidence": 0.95})

    def generate(self, history, message):
        self.generate_calls += 1
        return "Te escucho."


def test_manager_respects_allow_llm_gate():
    def closed_gate(message, llm_client=None, history=None):
        return replace(process_message(message, llm_client=llm_client, history=history),
                       allow_llm=False)

    llm = CountingLLM()
    result = ConversationManager(llm, safety_engine=closed_gate).handle_message(ChatSession(), "Hola")
    assert llm.generate_calls == 0
    assert result["message"] == FALLBACK_MESSAGE


def test_manager_generates_when_gate_is_open():
    llm = CountingLLM()
    result = ConversationManager(llm).handle_message(ChatSession(), "Hola")
    assert llm.generate_calls == 1
    assert result["source"] == "llm"


def test_generation_prompt_comes_from_protocol_a0(monkeypatch):
    sent = {}

    def fake_urlopen(request, timeout):
        sent.update(json.loads(request.data))
        return BytesIO(json.dumps({"message": {"content": "Hola"}}).encode("utf-8"))

    monkeypatch.setattr("llm.ollama_client.urlopen", fake_urlopen)
    OllamaClient().generate([], "Hola")
    assert sent["messages"][0] == {"role": "system",
                                   "content": get_protocol("A0")["instructions"]}
