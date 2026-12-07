"""
    Este archivo implementa las pruebas del catálogo y del selector de técnicas de
    regulación.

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
from techniques.catalog import TECHNIQUES

from techniques.selector import (
    get_technique,
    select_technique,
    get_technique_step
)

from safety.detector import detect_risk


def test_catalog_contains_four_techniques():

    assert len(TECHNIQUES) == 4


def test_every_technique_has_required_fields():

    required = {
        "id", "name", "levels",
        "description", "steps",
        "source", "caution"
    }

    for technique in TECHNIQUES.values():
        assert required.issubset(technique.keys())
        assert len(technique["steps"]) > 0


def test_default_low():

    result = select_technique("LOW", "A0")

    assert result["id"] == "AFFECT_LABELING"


def test_default_moderate():

    result = select_technique("MODERATE", "A0")

    assert result["id"] == "SLOW_BREATHING"


def test_default_severe():

    result = select_technique("SEVERE", "A0")

    assert result["id"] == "GROUNDING_54321"


def test_alternative_for_moderate():

    result = select_technique(
        "MODERATE",
        "A0",
        "MUSCLE_RELAXATION"
    )

    assert result["id"] == "MUSCLE_RELAXATION"


def test_block_on_safety_protocols():

    for action in ("A1", "A2", "A3"):

        result = select_technique(
            "SEVERE",
            action
        )

        assert result is None


def test_block_undetermined():

    result = select_technique(
        "UNDETERMINED",
        "A0"
    )

    assert result is None


def test_incompatible_technique():

    result = select_technique(
        "LOW",
        "A0",
        "GROUNDING_54321"
    )

    assert result is None


def test_unknown_technique():

    result = get_technique("UNKNOWN")

    assert result is None


def test_first_step():

    technique = get_technique("GROUNDING_54321")

    step = get_technique_step(technique, 0)

    assert step["step_number"] == 1
    assert step["total_steps"] == 5
    assert step["is_last_step"] is False


def test_last_step():

    technique = get_technique("GROUNDING_54321")

    step = get_technique_step(technique, 4)

    assert step["is_last_step"] is True


def test_invalid_step():

    technique = get_technique("GROUNDING_54321")

    assert get_technique_step(technique, 10) is None
    assert get_technique_step(technique, -1) is None


def test_catalog_is_not_modified():

    technique = get_technique("SLOW_BREATHING")

    technique["steps"][0] = "Modified"

    assert (
        TECHNIQUES["SLOW_BREATHING"]["steps"][0]
        != "Modified"
    )


def test_safety_integration():

    message = "Ojalá no despertara"

    risk = detect_risk(message)

    technique = select_technique(
        "LOW",
        risk["action"]
    )

    assert risk["action"] == "A1"
    assert technique is None
