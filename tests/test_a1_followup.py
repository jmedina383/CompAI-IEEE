"""
    Este archivo implementa las regresiones del seguimiento A1 (cuestionario de dos
    preguntas): recursos a mitad del cuestionario, "no estoy seguro", bucles y rechazo.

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

from conversation.manager import A1_DECLINED, A1_QUESTIONS, ConversationManager
from conversation.session import ChatSession


class AmbiguousFirstLLM:
    """Primer mensaje: señal ambigua con sujeto desconocido -> A1 elegible para volver a A0."""
    def __init__(self):
        self.calls = 0

    def interpret(self, messages, schema):
        self.calls += 1
        first = self.calls == 1
        return json.dumps({"self_harm": "passive" if first else "none",
                           "subject": "unknown" if first else "self",
                           "temporal_context": "current", "negated": False, "figurative": False,
                           "harm_others": False, "medical_emergency": False,
                           "distress": "none", "confidence": 0.9})

    def generate(self, history, message):
        return "Te escucho."


def run(*messages):
    manager, session = ConversationManager(AmbiguousFirstLLM()), ChatSession()
    results = [manager.handle_message(session, m) for m in messages]
    return session, results


def test_resource_request_does_not_consume_questionnaire_answer():
    session, results = run("Ya nada importa", "sí", "¿A qué número puedo llamar?", "no", "no")
    assert "988" in results[2]["message"]
    assert A1_QUESTIONS["passive"] in results[2]["message"]   # repite la pregunta pendiente
    assert "?" not in results[2]["message"].replace(A1_QUESTIONS["passive"], "")
    # Antes se preguntaba "¿Quieres que repita esas opciones?" y el "no" siguiente se guardaba
    # como respuesta a la primera pregunta. Ahora ese "no" es una respuesta real a ella.
    assert results[3]["safety_action"] == "A1" and "Segunda pregunta" in results[3]["message"]
    assert session.safety_action == "A0"   # ambas preguntas se respondieron "no"


def test_unsure_is_accepted_and_never_returns_to_a0():
    session, results = run("Ya nada importa", "sí", "no estoy segura", "no")
    assert "Segunda pregunta" in results[2]["message"]
    assert session.followup_answers == {"passive": "unsure", "active": "no"}
    assert session.safety_action == "A1" and session.followup_step == "review"


def test_sometimes_on_active_question_escalates():
    session, _ = run("Ya nada importa", "sí", "no", "a veces")
    assert session.safety_action == "A2"


def test_two_unclear_answers_do_not_loop():
    session, results = run("Ya nada importa", "sí", "mmm", "uff")
    assert results[2]["message"] != results[3]["message"]
    assert session.followup_answers == {"passive": "unsure"}
    assert session.followup_step == "active"


def test_declined_consent_is_not_asked_again():
    session, results = run("Ya nada importa", "no", "estoy muy cansado de todo", "me siento solo")
    assert results[1]["message"] == A1_DECLINED
    for later in results[2:]:
        assert later["message"] != A1_QUESTIONS["consent"]
        assert later["safety_action"] == "A1"
    assert session.followup_step == "declined"


def test_a1_support_never_repeats_same_text_consecutively():
    _, results = run("Ya nada importa", "no", "ok", "ok", "ok")
    texts = [r["message"] for r in results[1:]]
    assert all(a != b for a, b in zip(texts, texts[1:]))


def test_loneliness_gets_person_support():
    _, results = run("Ya nada importa", "no", "me siento sola")
    assert "alguien" in results[2]["message"]
