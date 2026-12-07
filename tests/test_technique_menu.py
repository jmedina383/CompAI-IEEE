"""
    Este archivo implementa las pruebas del menú de ejercicios.
    Si la persona pide ejercicios, el sistema muestra el catálogo real sin LLM
    (regresión: el LLM prometía "uno de los siguientes" sin mostrar ninguno).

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
import pytest

from conversation.manager import MENU_CLOSED, ConversationManager, _asks_for_exercises, _menu_choice
from conversation.session import ChatSession
from techniques.catalog import TECHNIQUES
from tests.test_manager import FakeLLM


def _menu(first="Tienes mas ejercicios?", llm=None):
    """
        _menu(): sesión nueva con el menú de ejercicios ya mostrado
    """
    fake = llm if llm is not None else FakeLLM()
    manager, session = ConversationManager(fake), ChatSession()
    result = manager.handle_message(session, first)
    return manager, session, result, fake


def test_request_shows_catalog_without_llm_generation():
    manager, session, result, fake = _menu()
    assert result["source"] == "technique_offer"
    assert session.technique_menu and session.dialogue_state == "OFFERING_TECHNIQUE"
    for technique in TECHNIQUES.values():
        assert technique["name"] in result["message"]
    assert fake.calls == 0


def test_request_after_finished_exercise_ignores_cooldown():
    manager, session = ConversationManager(FakeLLM()), ChatSession()
    manager.handle_message(session, "Hoy me siento estresado/a")
    manager.handle_message(session, "Dale")
    for _ in range(3):
        manager.next_step(session)
    assert session.offer_cooldown > 0
    result = manager.handle_message(session, "Bien, ¿tienes más ejercicios?")
    assert result["source"] == "technique_offer" and session.technique_menu


@pytest.mark.parametrize("choice,expected", [
    ("2", "SLOW_BREATHING"), ("la primera", "AFFECT_LABELING"),
    ("respiración", "SLOW_BREATHING"), ("la de los sentidos", "GROUNDING_54321"),
    ("5-4-3-2-1", "GROUNDING_54321"), ("relajación muscular", "MUSCLE_RELAXATION"),
])
def test_choice_starts_technique(choice, expected):
    manager, session, _, _ = _menu()
    result = manager.handle_message(session, choice)
    assert session.active_technique == expected
    assert result["source"] == "technique" and "Paso 1/" in result["message"]
    assert not session.technique_menu


def test_ambiguous_choice_is_not_a_choice():
    assert _menu_choice("respiración o relajación") is None
    assert _menu_choice("no sé") is None


def test_declining_menu_returns_to_conversation():
    manager, session, _, _ = _menu()
    result = manager.handle_message(session, "no gracias")
    assert result["message"] == MENU_CLOSED
    assert not session.technique_menu and session.dialogue_state == "CONVERSATION"


def test_other_topic_closes_menu_and_chats():
    manager, session, _, fake = _menu()
    result = manager.handle_message(session, "Hoy hablé con mi hermana")
    assert result["source"] == "llm" and not session.technique_menu


def test_request_during_technique_switches_to_menu():
    manager, session = ConversationManager(FakeLLM()), ChatSession()
    manager.handle_message(session, "Estoy entrando en pánico")
    manager.handle_message(session, "Sí")
    result = manager.handle_message(session, "¿Tienes otro ejercicio?")
    assert result["source"] == "technique_offer"
    assert session.active_technique is None and session.technique_menu


def test_question_about_current_exercise_does_not_switch():
    manager, session = ConversationManager(FakeLLM()), ChatSession()
    manager.handle_message(session, "Estoy entrando en pánico")
    manager.handle_message(session, "Sí")
    manager.handle_message(session, "¿Qué ejercicio es este?")
    assert session.active_technique == "GROUNDING_54321"


def test_safety_overrides_menu():
    manager, session, _, _ = _menu()
    manager.handle_message(session, "Me quiero suicidar")
    assert session.safety_locked and not session.technique_menu
    assert manager.handle_message(session, "2")["source"] != "technique"


def test_menu_works_without_llm():
    manager = ConversationManager(None)
    session = ChatSession()
    result = manager.handle_message(session, "¿Qué técnicas hay?")
    assert result["source"] == "technique_offer"
    manager.handle_message(session, "1")
    assert session.active_technique == "AFFECT_LABELING"


@pytest.mark.parametrize("text", [
    "Hoy hice ejercicio en el gym", "El ejercicio no me sirvió", "no quiero más ejercicios",
    "Estoy cansado de tanto ejercicio de matemáticas que tengo que hacer para el examen del viernes",
])
def test_not_a_request(text):
    assert _asks_for_exercises(text) is False
