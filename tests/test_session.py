"""
    Este archivo implementa las pruebas del estado de sesión (historial, técnicas e
    interrupción por protocolo).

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
from conversation.session import ChatSession


def test_new_session():

    session = ChatSession()

    assert session.history == []
    assert session.active_technique is None
    assert session.current_step == 0
    assert session.safety_locked is False


def test_independent_sessions():

    a = ChatSession()
    b = ChatSession()

    a.add_message("user", "Hola")

    assert len(a.history) == 1
    assert len(b.history) == 0
    assert a.session_id != b.session_id


def test_history_limit():

    session = ChatSession()

    for i in range(25):
        session.add_message("user", str(i))

    assert len(session.history) == 20
    assert session.history[0]["content"] == "5"


def test_technique_progress():

    session = ChatSession()

    session.start_technique("GROUNDING_54321")

    assert session.current_step == 0

    session.advance_step()

    assert session.current_step == 1

    session.stop_technique()

    assert session.active_technique is None
    assert session.current_step == 0


def test_safety_interrupts_technique():

    session = ChatSession()

    session.start_technique("GROUNDING_54321")

    session.activate_safety("A3")

    assert session.safety_locked is True
    assert session.safety_action == "A3"
    assert session.active_technique is None
    assert session.current_step == 0
