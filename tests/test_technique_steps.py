"""
    Este archivo implementa las pruebas del avance de pasos en las técnicas.
    El paso solo avanza con next_step() (botón "Siguiente paso"); lo que la
    persona escribe entre pasos es conversación libre y nunca mueve el paso.
    Incluye la regresión del etiquetado emocional ("Cansancio" repetía el paso 2).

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
from conversation.manager import (
    STEP_HINT, TECHNIQUE_ACK, TECHNIQUE_DONE, TECHNIQUE_STOPPED, TECHNIQUE_WAIT, ConversationManager
)
from conversation.session import ChatSession
from tests.test_manager import FakeLLM


def _start(first_message, consent="Dale", llm=None):
    """
        _start(): abre una sesión, acepta la técnica ofrecida y la devuelve
    """
    fake = llm if llm is not None else FakeLLM()
    manager, session = ConversationManager(fake), ChatSession()
    manager.handle_message(session, first_message)
    manager.handle_message(session, consent)
    assert session.active_technique is not None
    return manager, session


def test_free_text_during_technique_is_conversation():
    # Conversación reportada: 'Cansancio' recibe respuesta y el paso no cambia.
    manager, session = _start("Hoy me siento estresado/a")
    assert session.active_technique == "AFFECT_LABELING"
    result = manager.handle_message(session, "Cansancio")
    assert result["source"] == "llm"
    assert session.current_step == 0
    assert session.active_technique == "AFFECT_LABELING"


def test_button_advances_and_finishes_technique():
    manager, session = _start("Hoy me siento estresado/a")
    second = manager.next_step(session)
    assert session.current_step == 1 and "Paso 2/3" in second["message"]
    manager.next_step(session)
    done = manager.next_step(session)
    assert done["message"] == TECHNIQUE_DONE
    assert session.active_technique is None


def test_typed_next_word_does_not_advance():
    manager, session = _start("Estoy entrando en pánico", consent="Sí")
    for text in ("listo", "siguiente", "ya lo hice"):
        result = manager.handle_message(session, text)
        assert result["message"] == STEP_HINT
    assert session.current_step == 0


def test_typed_stop_still_stops_technique():
    # Detener por texto se conserva: 'me siento peor' no debe depender de un botón.
    manager, session = _start("Estoy entrando en pánico", consent="Sí")
    result = manager.handle_message(session, "me siento peor, quiero parar")
    assert result["message"] == TECHNIQUE_STOPPED
    assert session.active_technique is None


def test_stop_button_stops_technique():
    manager, session = _start("Estoy entrando en pánico", consent="Sí")
    result = manager.stop_exercise(session)
    assert result["message"] == TECHNIQUE_STOPPED
    assert session.active_technique is None
    assert manager.stop_exercise(session) is None


def test_repeat_shows_same_step():
    manager, session = _start("Estoy entrando en pánico", consent="Sí")
    result = manager.handle_message(session, "repetir")
    assert "Paso 1/5" in result["message"] and session.current_step == 0


def test_without_llm_free_text_waits_with_fixed_text():
    manager, session = ConversationManager(None), ChatSession()
    manager.handle_message(session, "Estoy entrando en pánico")
    manager.handle_message(session, "Sí")
    assert session.active_technique is not None
    result = manager.handle_message(session, "veo una mesa")
    assert result["message"] == TECHNIQUE_WAIT
    assert session.current_step == 0


def test_next_step_without_technique_returns_none():
    manager, session = ConversationManager(FakeLLM()), ChatSession()
    assert manager.next_step(session) is None


def test_next_step_blocked_while_protocol_active():
    manager, session = _start("Estoy entrando en pánico", consent="Sí")
    manager.handle_message(session, "Me quiero suicidar")
    assert session.safety_locked and session.active_technique is None
    assert manager.next_step(session) is None


def test_button_reply_is_saved_in_history_without_user_turn():
    manager, session = _start("Hoy me siento estresado/a")
    before = len(session.history)
    manager.next_step(session)
    assert len(session.history) == before + 1
    assert session.history[-1]["role"] == "assistant"


def test_llm_reply_naming_grounding_is_not_blocked():
    # Conversación reportada: el filtro tomaba "5-4-3-2-1" por un teléfono.
    llm = FakeLLM(answer="Muy bien, ya tienes las cinco cosas del ejercicio 5-4-3-2-1.")
    manager, session = ConversationManager(llm), ChatSession()
    manager.handle_message(session, "Tienes mas ejercicios?")
    manager.handle_message(session, "4")
    result = manager.handle_message(
        session, "Veo una pantalla, un teclado, un mouse, un escritorio y una lampara.")
    assert result["source"] == "llm"
    assert session.current_step == 0


def test_blocked_reply_during_technique_uses_exercise_text(caplog):
    llm = FakeLLM(answer="Llama al 787-555-1234.")
    manager, session = _start("Estoy entrando en pánico", consent="Sí", llm=llm)
    with caplog.at_level("WARNING", logger="compai"):
        result = manager.handle_message(session, "veo la ventana")
    assert result["source"] == "output_blocked"
    assert result["message"] == TECHNIQUE_ACK
    assert "recurso_no_aprobado" in caplog.text
    assert "veo la ventana" not in caplog.text   # el registro no guarda texto del usuario
