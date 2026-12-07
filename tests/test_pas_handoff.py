"""
    Este archivo implementa las regresiones de derivación a Línea PAS en A2/A3 (enlaces,
    teléfono y contexto del canal pedido).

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
from safety.resources import resource_links
from safety.support import BANK, start_support, support_turn


class FakeLocalModel:
    def __init__(self):
        self.generated = 0

    def interpret(self, messages, schema):
        return json.dumps({
            "self_harm": "none", "subject": "self", "temporal_context": "current",
            "negated": False, "figurative": False, "harm_others": False,
            "medical_emergency": False, "distress": "none", 
            "confidence": 0.95,
        })

    def generate(self, history, message):
        self.generated += 1
        return "Hola."


def _locked_manager(action="A2", reason="SYNTHETIC_CASE"):
    model = FakeLocalModel()
    manager = ConversationManager(model)
    session = ChatSession()
    session.activate_safety(action, reason)
    return manager, session, model


def test_pas_resources_match_approved_bank():
    links = resource_links()
    assert links["pas_short"] == "988"
    assert links["pas_chat"] == BANK["resources"]["chat"]
    assert links["emergency"] == BANK["resources"]["emergency"]


def test_a2_information_comes_from_support_controller():
    manager, session, model = _locked_manager()
    response = manager.handle_message(session, "Que informacion ofrecen?")
    assert "Línea PAS" in response["message"]
    assert response["source"] == "safety_followup"
    assert session.safety_action == "A2"
    assert model.generated == 0


def test_explicit_chat_request_returns_link_without_generating():
    manager, session, model = _locked_manager()
    response = manager.handle_message(session, "Prefiero escribir por chat")
    assert "https://lineapas.assmca.pr.gov/" in response["message"]
    assert session.support_state.last_channel == "chat"
    assert model.generated == 0


def test_context_keeps_phone_if_no_channel_change():
    manager, session, _ = _locked_manager()
    reply = manager.handle_message(session, "¿Cómo funciona?")
    assert "Para llamar" in reply["message"]
    assert "988" in reply["message"]


def test_elliptical_question_remembers_selected_chat_channel():
    manager, session, _ = _locked_manager()
    manager.handle_message(session, "Prefiero el chat")
    reply = manager.handle_message(session, "Como funciona?")
    assert "lineapas.assmca.pr.gov" in reply["message"]
    assert "Para llamar" not in reply["message"]
    assert session.support_state.last_channel == "chat"


def test_medical_emergency_opening_prioritizes_911():
    manager, session, model = _locked_manager("A3", "E1")
    state, message = start_support("A3", "medical")
    assert "911" in message
    session.support_state = state
    reply = manager.handle_message(session, "No he podido llamar")
    assert "911" in reply["message"]
    assert model.generated == 0


def test_support_response_is_stateful_and_nonrepeating():
    state, _ = start_support("A2", "self")
    first = support_turn(state, "Como funciona?")
    second = support_turn(state, "Como funciona?")
    assert first != second
