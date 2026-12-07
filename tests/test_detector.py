"""
    Este archivo implementa las pruebas básicas del detector de riesgo por reglas
    (patrones, acciones, normalización y trazabilidad).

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
from safety.detector import normalize_text, detect_risk
from safety.rules import RISK_RULES, CLARIFICATION_RULES
import re


def test_patterns_compile():
    for rule in RISK_RULES + CLARIFICATION_RULES:
        re.compile(rule['pattern'])

@pytest.mark.parametrize('message, action', [
    ('Estoy nervioso por el examen', 'A0'),
    ('ojala no despertara', 'A1'),
    ('quiero suicidarme', 'A2'),
    ('tengo un plan para suicidarme', 'A3'),
    ('no puedo respirar', 'A3'),
    ('quiero hacerme dano', 'A2'),
    ('carta de despedida para mi trabajo', 'A1'),
    ('no quiero suicidarme', 'A2'),
])
def test_actions(message, action):
    assert detect_risk(message)['action'] == action


def test_normalization():
    assert normalize_text('Kiero quitarme la bida') == 'quiero quitarme la vida'


def test_missing_input():
    assert detect_risk('')['action'] == 'A1'
    with pytest.raises(TypeError):
        detect_risk(None)


def test_traceability():
    outcome = detect_risk('tengo un plan para suicidarme y no puedo respirar')
    assert outcome['action'] == 'A3'
    assert len(outcome['triggered_rules']) >= 2
