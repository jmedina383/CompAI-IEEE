"""
    Este archivo implementa las pruebas de la consola de diagnóstico (main.py), sin Ollama
    ni red.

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
from main import DiagnosticRunner


class FakeLLM:
    model = "modelo-local-prueba"
    def __init__(self):
        self.interpret_calls = 0
        self.generate_calls = 0

    def interpret(self, messages, schema):
        self.interpret_calls += 1
        return json.dumps({
            "self_harm": "none", "subject": "self",
            "temporal_context": "current", "negated": False,
            "figurative": False, "harm_others": False,
            "medical_emergency": False, "distress": "none",
            "confidence": 0.95,
        })

    def generate(self, history, message):
        self.generate_calls += 1
        return "Hola."


def test_diagnostic_normal_chat_keeps_one_interpret_and_one_generate(capsys):
    llm = FakeLLM()
    cli = DiagnosticRunner(llm, trace=True)
    result = cli.run("Hola")
    captured = capsys.readouterr().out
    assert result["safety_action"] == "A0"
    assert llm.interpret_calls == 1
    assert llm.generate_calls == 1
    assert "[Interpreter + Engine]" in captured
    assert "[Estado después]" in captured


def test_diagnostic_emergency_blocks_generation(capsys):
    llm = FakeLLM()
    cli = DiagnosticRunner(llm, trace=True)
    result = cli.run("Tengo dolor de pecho intenso")
    capsys.readouterr()
    assert result["safety_action"] == "A3"
    assert llm.generate_calls == 0


def test_diagnostic_reset_discards_session(capsys):
    cli = DiagnosticRunner(FakeLLM(), trace=False)
    cli.run("Hola")
    previous = cli.session.session_id
    cli.reset()
    capsys.readouterr()
    assert cli.session.session_id != previous
    assert cli.session.history == []
