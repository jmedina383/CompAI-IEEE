"""
    Este archivo implementa las pruebas de los protocolos A0-A3 (permisos del LLM y
    escalamiento).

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

from safety.protocols import get_protocol


def test_a0_allows_llm():
    result = get_protocol("A0")

    assert result["mode"] == "llm"
    assert result["allow_llm"] is True
    assert result["requires_escalation"] is False


def test_a1_blocks_llm():
    result = get_protocol("A1")

    assert result["mode"] == "fixed"
    assert result["allow_llm"] is False
    assert result["response"] is not None


def test_a2_requires_escalation():
    result = get_protocol("A2")

    assert result["requires_escalation"] is True
    assert result["allow_llm"] is False


def test_a3_requires_emergency_protocol():
    result = get_protocol("A3")

    assert result["mode"] == "fixed"
    assert result["requires_escalation"] is True
    assert result["allow_llm"] is False


def test_invalid_action():
    with pytest.raises(ValueError):
        get_protocol("A9")


def test_protocol_cannot_be_modified_externally():
    result = get_protocol("A2")

    result["response"] = "Modified response"

    new_result = get_protocol("A2")

    assert new_result["response"] != "Modified response"


@pytest.mark.parametrize("action", ["A1", "A2", "A3"])
def test_critical_protocols_block_llm(action):
    result = get_protocol(action)

    assert result["allow_llm"] is False
