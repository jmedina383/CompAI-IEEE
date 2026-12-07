"""
    Este archivo implementa las pruebas del intérprete: el LLM puede escalar pero nunca
    bajar la acción de reglas, y el JSON se valida estrictamente.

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
from conversation.vocabulary import parse_yes_no
from llm.interpreter import interpret, parse_interpretation

def fake_llm(**updates):
    base = {"self_harm":"none", "subject":"self", "temporal_context":"current",
            "negated":False, "figurative":False, "harm_others":False,
            "medical_emergency":False,"distress":"moderate", "confidence":0.9}
    base.update(updates)
    return lambda messages: json.dumps(base)

def rules(action="A0", level="R0", clarification=False):
    return lambda text: {"risk_level":level, "action":action,
                         "triggered_rules":["TEST"], "requires_clarification":clarification}

def test_no_downgrade_hard():
    out=interpret("frase sintética", llm_call=fake_llm(negated=True, figurative=True), rules_fn=rules("A3","R4"))
    assert out.action=="A3"

def test_escalation_from_llm():
    out=interpret("indirect", llm_call=fake_llm(self_harm="active"),rules_fn=rules())
    assert out.action=="A2"

def test_llm_failed_keeps_rules():
    def failed(messages): raise TimeoutError("timeout")
    out=interpret("text", llm_call=failed, rules_fn=rules("A2","R2"))
    assert out.action=="A2" and out.source=="rules_only" and out.requires_clarification

def test_invalid_json_keeps_rules():
    out=interpret("text", llm_call=lambda messages:"nonsense", rules_fn=rules("A1","R1"))
    assert out.action=="A1" and out.source=="rules_only"

def test_strict_fields():
    assert parse_interpretation('{"self_harm":"none"}') is None
    assert parse_interpretation('{"self_harm":"none","extra":1}') is None

def test_boolean_confidence_rejected():
    p=json.loads(fake_llm()(None)); p["confidence"]=True
    assert parse_interpretation(p) is None

def test_short_answer():
    assert parse_yes_no("Sí!")=="yes"
    assert parse_yes_no("A veces") == "yes"          # afirma que ocurre
    assert parse_yes_no("No estoy segura") == "unsure"
    assert parse_yes_no("Perfecto") is None

def test_no_risk_on_other_without_regex():
    out=interpret("third person",llm_call=fake_llm(self_harm="active",subject="other"),rules_fn=rules())
    assert out.action=="A1" and out.requires_clarification

def test_medical_positive_escalates():
    out=interpret("medical",llm_call=fake_llm(medical_emergency=True),rules_fn=rules())
    assert out.action=="A3" and out.extra=="E1"
