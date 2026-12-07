"""
    Este archivo implementa las pruebas de integración del acompañamiento A2/A3 con
    memoria.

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


class FakeLocalLLM:
    def __init__(self):
        self.generations = 0

    def interpret(self, messages, schema):
        return json.dumps({
            "self_harm": "none", "subject": "self", "temporal_context": "current",
            "negated": False, "figurative": False, "harm_others": False,
            "medical_emergency": False, "distress": "none", 
            "confidence": 0.95,
        })

    def generate(self, history, message):
        self.generations += 1
        return "Respuesta de prueba"


def test_explains_call_after_opening():
    client = FakeLocalLLM()
    manager = ConversationManager(client)
    session = ChatSession()
    manager.handle_message(session, "Pienso en suicidarme casi todos los dias")
    assert session.safety_action in ("A2", "A3")
    assert session.support_state is not None
    answer = manager.handle_message(session, "Como funciona?")
    assert "Para llamar" in answer["message"]
    assert "988" in answer["message"]
    assert client.generations == 0


def test_repeated_question_advances_not_identical():
    manager = ConversationManager(FakeLocalLLM())
    session = ChatSession()
    session.activate_safety("A2", "SCENARIO")
    session.support_state = __import__("safety.support", fromlist=["start_support"]).start_support("A2")[0]
    first = manager.handle_message(session, "Como funciona?")["message"]
    second = manager.handle_message(session, "Como funciona?")["message"]
    assert first != second


def test_escalation_to_emergency_persists():
    manager = ConversationManager(FakeLocalLLM())
    session = ChatSession()
    session.activate_safety("A2", "SCENARIO")
    session.support_state = __import__("safety.support", fromlist=["start_support"]).start_support("A2")[0]
    result = manager.handle_message(session, "Tengo dolor de pecho intenso")
    assert result["safety_action"] == "A3"
    assert session.support_state.action == "A3"
    assert "911" in result["message"]


def test_medical_initial_response_is_specific():
    manager = ConversationManager(FakeLocalLLM())
    session = ChatSession()
    result = manager.handle_message(session, "Tengo dolor de pecho intenso")
    assert "911" in result["message"]
    assert session.support_state.kind == "medical"
