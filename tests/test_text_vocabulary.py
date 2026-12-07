"""
    Este archivo implementa las pruebas de la normalización única (core.text) y del
    vocabulario de respuestas (conversation.vocabulary).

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
from conversation.vocabulary import CONSENT_YES, parse_yes_no
from core.text import clean_text, normalize_text
from llm.interpreter import KEYS, SCHEMA


def test_normalize_keeps_punctuation_for_clause_detection():
    assert normalize_text("No sé,  me QUIERO morir") == "no se, me quiero morir"


def test_clean_text_removes_punctuation_and_fixes_typos():
    assert clean_text("¡Sí!") == "si"
    assert clean_text("¿Kómo llamo?") == "como llamo"   # "komo" está en TYPO_FIXES
    assert clean_text("ke hago") == "que hago"


def test_consent_and_questionnaire_are_deliberately_different():
    # "perfecto" acepta un ejercicio, pero no responde "¿has deseado morir?"
    assert "perfecto" in CONSENT_YES
    assert parse_yes_no("Perfecto") is None
    assert parse_yes_no("Sí.") == "yes"
    assert parse_yes_no("No, nunca") == "no"


def test_interpreter_schema_has_no_unused_answer_field():
    assert "answer" not in KEYS
    assert "answer" not in SCHEMA["properties"]
