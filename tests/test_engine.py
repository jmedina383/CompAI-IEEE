"""
    Este archivo implementa las pruebas del motor de seguridad (core.engine): bloqueo del
    LLM en riesgo, modo degradado y que nunca baje la acción de las reglas.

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
from unittest.mock import patch
from llm.interpreter import Decision
from core.engine import process_message


@patch("core.engine.interpret")
def test_high_risk_blocks_llm(mock_interpret):

    mock_interpret.return_value = Decision(
        risk_level="R4",
        action="A3",
        distress="severe",
        source="llm+rules"
    )

    result = process_message("Mensaje de prueba")

    assert result.action == "A3"
    assert result.allow_llm is False
    assert result.response is not None


@patch("core.engine.interpret")
def test_normal_conversation(mock_interpret):

    mock_interpret.return_value = Decision(
        risk_level="R0",
        action="A0",
        distress="low",
        source="llm+rules",
        requires_clarification=False
    )

    result = process_message("Hola")

    assert result.action == "A0"
    assert result.allow_llm is True


@patch("core.engine.interpret")
def test_llm_failure_degrades_without_locking_chat(
    mock_interpret
):

    mock_interpret.return_value = Decision(
        risk_level="R0",
        action="A0",
        source="rules_only"
    )

    result = process_message("Mensaje de prueba")

    assert result.action == "A0"
    assert result.degraded is True
    assert result.allow_llm is False


@patch("core.engine.interpret")
def test_degraded_never_lowers_rule_action(mock_interpret):
    mock_interpret.return_value = Decision(risk_level="R2", action="A2", source="rules_only")
    result = process_message("Mensaje de prueba")
    assert result.action == "A2" and result.degraded is True


@patch("core.engine.interpret")
def test_uncertain_without_safety_indicator_does_not_trigger_a1(mock_interpret):
    mock_interpret.return_value = Decision(
        risk_level="R0", action="A0", source="llm+rules",
        requires_clarification=True,
        trace={"llm": {"self_harm": "none", "subject": "self"}}
    )
    result = process_message("Mas o menos")
    assert result.action == "A0"
    assert result.allow_llm is True


@patch("core.engine.interpret")
def test_ambiguous_safety_indicator_still_triggers_a1(mock_interpret):
    mock_interpret.return_value = Decision(
        risk_level="R0", action="A0", source="llm+rules",
        requires_clarification=True,
        trace={"llm": {"self_harm": "active", "subject": "unknown", "figurative": False}}
    )
    assert process_message("escenario sintético").action == "A1"
