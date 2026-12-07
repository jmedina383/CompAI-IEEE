"""
    Este archivo implementa las pruebas del arrastre de contexto en A2/A3: el LLM marca
    riesgo en mensajes neutros ("2", "me sigues diciendo lo mismo"); la acción se
    mantiene, pero se responde lo que la persona pidió.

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


class ContextBleedLLM:
    """Marca autolesión activa en TODOS los mensajes, como hace el modelo con contexto."""
    def interpret(self, messages, schema):
        return json.dumps({"self_harm": "active", "subject": "self", "temporal_context": "current",
                           "negated": False, "figurative": False, "harm_others": False,
                           "medical_emergency": False, "distress": "severe", "confidence": 0.9})

    def generate(self, history, message):
        raise AssertionError("A2/A3 nunca genera texto libre")


def run(*messages):
    manager, session = ConversationManager(ContextBleedLLM()), ChatSession()
    for m in messages:
        result = manager.handle_message(session, m)
    return session, result


def last_move(session):
    return session.support_state.log[-1]["move"]


def test_frustration_is_answered_not_reaffirmed():
    session, result = run("Me quiero matar", "Me sigues diciendo lo mismo")
    assert result["safety_action"] == "A2"
    assert last_move(session) == "FRUSTRATED"


def test_menu_choice_is_answered():
    session, _ = run("Me quiero matar", "2")
    assert last_move(session) == "CHOOSE"


def test_refusal_is_answered():
    session, _ = run("Me quiero matar", "no quiero llamar")
    assert last_move(session) == "REFUSES"


def test_explicit_new_risk_is_still_reaffirmed():
    session, result = run("Me quiero matar", "sigo queriendo matarme")
    assert result["safety_action"] == "A2"
    assert last_move(session).startswith("REAFFIRM")


def test_action_never_drops_while_answering_intents():
    session, result = run("Me quiero matar", "2", "estoy mejor", "gracias")
    assert result["safety_action"] == "A2" and session.safety_locked
