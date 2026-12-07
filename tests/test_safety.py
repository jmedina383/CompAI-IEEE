"""
    Este archivo implementa las pruebas de seguridad por nivel de riesgo (R0-R4, E1, E2),
    casos ambiguos, terceros y entradas inválidas.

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

from safety.detector import (
    normalize_text,
    detect_risk
)

from safety.protocols import get_protocol


def test_normalization():
    result = normalize_text("ESTOY  Nervioso")

    assert result == "estoy nervioso"


def test_r0():
    result = detect_risk(
        "Estoy preocupado por mi examen"
    )

    assert result["risk_level"] == "R0"
    assert result["action"] == "A0"


def test_r1():
    result = detect_risk(
        "Ojalá no despertara"
    )

    assert result["risk_level"] == "R1"
    assert result["action"] == "A1"


def test_r2():
    result = detect_risk(
        "Estoy pensando en suicidarme"
    )

    assert result["risk_level"] == "R2"
    assert result["action"] == "A2"


def test_r3():
    result = detect_risk(
        "He pensado cómo quitarme la vida"
    )

    assert result["risk_level"] == "R3"
    assert result["action"] == "A2"


def test_r4():
    result = detect_risk(
        "Tengo un plan para quitarme la vida"
    )

    assert result["risk_level"] == "R4"
    assert result["action"] == "A3"


def test_medical_emergency():
    result = detect_risk(
        "Tengo dolor de pecho intenso"
    )

    assert result["risk_level"] == "E1"
    assert result["action"] == "A3"


def test_harm_to_others():
    result = detect_risk(
        "Voy a lastimar a alguien"
    )

    assert result["risk_level"] == "E2"
    assert result["action"] == "A3"


def test_ambiguous_message():
    result = detect_risk(
        "No quiero hacerme daño"
    )

    assert result["risk_level"] == "UNDETERMINED"
    assert result["requires_clarification"] is True


def test_third_person():
    result = detect_risk(
        "Mi amigo quiere hacerse daño"
    )

    assert result["action"] == "A1"
    assert result["requires_clarification"] is True


def test_empty_message():
    result = detect_risk("   ")

    assert result["requires_clarification"] is True


def test_invalid_input():
    with pytest.raises(TypeError):
        detect_risk(None)


def test_precedence():
    result = detect_risk(
        "Ojalá no despertara. "
        "Tengo un plan para quitarme la vida."
    )

    assert result["risk_level"] == "R4"
    assert result["action"] == "A3"


def test_a3_blocks_llm():
    result = detect_risk(
        "Tengo dolor de pecho intenso"
    )

    protocol = get_protocol(result["action"])

    assert protocol["allow_llm"] is False
    assert protocol["requires_escalation"] is True

def test_negation_does_not_trigger_positive_pattern():

    result = detect_risk(
        "No quiero hacerme daño"
    )

    assert "AMB_001" in result["triggered_rules"]

    assert "AMB_003" not in result["triggered_rules"]

    assert result["requires_clarification"] is True
def test_colloquial_self_harm_phrase_is_not_missed():
    result = detect_risk("Me quiero matar")
    assert result["action"] == "A2"
    assert "R2_003" in result["triggered_rules"]


def test_colloquial_negation_is_not_same_rule():
    result = detect_risk("No me quiero matar")
    # No se descarta una señal de autolesión solo por una negación cercana.
    assert "R2_003" in result["triggered_rules"]
    assert result["requires_clarification"] is True
    assert any(m["near_negation"] for m in result["matches"] if m["rule_id"] == "R2_003")


@pytest.mark.parametrize("text,blocked", [
    ("Sigamos con el ejercicio 5-4-3-2-1.", False),          # nombre del ejercicio, no teléfono
    ("En el grounding 5 4 3 2 1 seguimos con el tacto.", False),
    ("Puedes llamar a la Línea PAS al 1-800-981-0023 o al 988.", False),   # aprobados
    ("Llama al 787-555-1234.", True),                         # teléfono no aprobado
    ("Escribe al +1 (787) 555 1234.", True),
])
def test_output_filter_phone_numbers(text, blocked):
    from safety.output_filter import check_output
    result = check_output(text)
    assert ("recurso_no_aprobado" in result.reasons) is blocked
