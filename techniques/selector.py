"""
@file techniques/selector.py
@brief Selection of regulation techniques.

A technique is only chosen with action A0. In practice, the default
technique of the level is offered (DEFAULT_TECHNIQUES). The exercise menu
that the person asks for reads the full catalog (manager).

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

from copy import deepcopy

from techniques.catalog import TECHNIQUES


## Technique offered by default for each distress level.
DEFAULT_TECHNIQUES = {
    "LOW": "AFFECT_LABELING",
    "MODERATE": "SLOW_BREATHING",
    "SEVERE": "GROUNDING_54321"
}


def get_technique(technique_id):
    """
    @brief Find a technique in the catalog by its id.

    @param technique_id Id of the technique, such as "SLOW_BREATHING".
    @return A copy of the technique (so the catalog is not changed), or None if it does not exist.
    """
    # Look up the technique
    technique = TECHNIQUES.get(technique_id)

    # Stop if the id is unknown
    if technique is None:
        return None

    return deepcopy(technique)



def select_technique(distress_level, safety_action, technique_id=None):
    """
    @brief Choose the technique to offer.

    A technique is only offered with safety action A0 and a known distress level.

    @param distress_level Distress level: LOW, MODERATE or SEVERE.
    @param safety_action Safety action of the message: A0, A1, A2 or A3.
    @param technique_id Specific technique to use. None uses the default for the level.
    @return The technique dict, or None if it cannot be offered.
    """
    # An active safety protocol or an undetermined distress level blocks the offer
    if safety_action != "A0":
        return None
    if distress_level not in DEFAULT_TECHNIQUES:
        return None

    # Use the default technique of the level when none is given
    if technique_id is None:
        technique_id = DEFAULT_TECHNIQUES[distress_level]
    technique = get_technique(technique_id)

    # The technique must exist and fit the level
    if technique is None:
        return None
    if distress_level not in technique["levels"]:
        return None

    return technique


def get_technique_step(technique, step_index):
    """
    @brief Get one step of a technique.

    @param technique Technique dict. May be None.
    @param step_index Index of the step, starting at 0.
    @return A dict with the step number, total steps, message and whether it is
            the last step; None if the technique or the step does not exist.
    """
    # Stop if there is no technique
    if technique is None:
        return None

    steps = technique["steps"]

    # Stop if the index is out of range
    if not 0 <= step_index < len(steps):
        return None

    # Build the step info; step numbers shown to the user start at 1
    return {
        "technique_id": technique["id"],
        "step_number": step_index + 1,
        "total_steps": len(steps),
        "message": steps[step_index],
        "is_last_step": (
            step_index == len(steps) - 1
        )
    }
