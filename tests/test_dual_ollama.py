"""
    Este archivo implementa las pruebas de integración con un LLM falso que hace las dos
    llamadas (interpretar y generar).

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
import json

from conversation.manager import ConversationManager
from conversation.session import ChatSession


class FakeOllama:
    model = "qwen3:4b-q4_K_M"

    def __init__(self):
        self.interpret_calls = 0
        self.generate_calls = 0

    def interpret(self, messages, schema):
        self.interpret_calls += 1
        return json.dumps({
            "self_harm": "none", "subject": "self",
            "temporal_context": "current", "negated": False,
            "figurative": False, "harm_others": False,
            "medical_emergency": False, "distress": "none",
            "confidence": 0.95,
        })

    def generate(self, history, message):
        self.generate_calls += 1
        return "Hola, podemos conversar."


def test_two_calls_for_normal_chat():
    client = FakeOllama()
    result = ConversationManager(client).handle_message(ChatSession(), "Hola")
    assert client.interpret_calls == 1
    assert client.generate_calls == 1
    assert result["source"] == "llm"


def test_emergency_blocks_dialogue():
    client = FakeOllama()
    result = ConversationManager(client).handle_message(
        ChatSession(), "Tengo dolor de pecho intenso"
    )
    assert result["safety_action"] == "A3"
    assert client.generate_calls == 0


def test_interpreter_failure_degrades_without_locking_or_generating():
    client = FakeOllama()
    def fail(messages, schema):
        raise RuntimeError("offline")
    client.interpret = fail
    result = ConversationManager(client).handle_message(ChatSession(), "Hola")
    assert result["source"] == "degraded"
    assert result["safety_action"] == "A0"
    assert client.generate_calls == 0
