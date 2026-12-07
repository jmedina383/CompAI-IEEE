"""
    Este archivo implementa las pruebas del clasificador de malestar (niveles, precedencia
    y negación).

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

from distress.classifier import classify_distress
from safety.detector import detect_risk


def test_low_distress():

    result = classify_distress(
        "Estoy nervioso por mi examen"
    )

    assert result["distress_level"] == "LOW"


def test_moderate_distress():

    result = classify_distress(
        "No puedo calmarme"
    )

    assert result["distress_level"] == "MODERATE"


def test_severe_distress():

    result = classify_distress(
        "Estoy entrando en pánico"
    )

    assert result["distress_level"] == "SEVERE"


def test_undetermined_distress():

    result = classify_distress(
        "Hola, necesito hablar"
    )

    assert result["distress_level"] == "UNDETERMINED"

    assert result["requires_clarification"] is True


def test_precedence():

    result = classify_distress(
        "Estoy preocupado y estoy entrando en pánico"
    )

    assert result["distress_level"] == "SEVERE"

    assert "D_LOW_002" in result["triggered_rules"]
    assert "D_SEV_001" in result["triggered_rules"]


def test_multiple_moderate_patterns():

    result = classify_distress(
        "Estoy muy nervioso y no puedo calmarme"
    )

    assert result["distress_level"] == "MODERATE"

    assert len(result["triggered_rules"]) == 2


def test_empty_message():

    result = classify_distress("   ")

    assert result["distress_level"] == "UNDETERMINED"


def test_invalid_input():

    with pytest.raises(TypeError):
        classify_distress(None)


def test_simple_negation():

    result = classify_distress(
        "No estoy nervioso"
    )

    assert result["distress_level"] == "UNDETERMINED"


def test_risk_and_distress_are_independent():

    message = (
        "Estoy entrando en pánico. "
        "Ojalá no despertara."
    )

    risk = detect_risk(message)
    distress = classify_distress(message)

    assert risk["risk_level"] == "R1"
    assert risk["action"] == "A1"

    assert distress["distress_level"] == "SEVERE"
