"""
@file distress/classifier.py
@brief Distress classifier.

Returns LOW, MODERATE, SEVERE or UNDETERMINED from text patterns and,
when available, from the LLM label. It only decides whether a regulation
technique is OFFERED. It never affects the safety action.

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
from distress.rules import DISTRESS_LEVELS, DISTRESS_RULES
from core.text import normalize_text
from safety.detector import find_matches


def build_distress_result(level, triggered_rules):
    """
    @brief Build the result dict of the classifier.

    @param level Distress level: LOW, MODERATE, SEVERE or UNDETERMINED.
    @param triggered_rules Ids of the rules that matched.
    @return A dict with the level, its display name, the rules and whether clarification is needed.
    """
    # Get the display name of the level
    if level == "UNDETERMINED":
        name = "Indeterminado"
    else:
        name = DISTRESS_LEVELS[level]["name"]

    # Only an undetermined level needs clarification
    return {
        "distress_level": level,
        "distress_name": name,
        "triggered_rules": triggered_rules,
        "requires_clarification": (
            level == "UNDETERMINED"
        )
    }


def classify_distress(message):
    """
    @brief Classify the distress of a message with DISTRESS_RULES.

    A nearby negation ("no estoy muy nervioso") cancels the match.
    Without matches it returns UNDETERMINED; it does not invent a level.

    @param message Text written by the user.
    @return The result dict built by build_distress_result().
    @throws TypeError If message is not a string.
    """
    # Validate the input type
    if not isinstance(message, str):
        raise TypeError("El mensaje debe ser texto.")

    # Normalize the text; an empty message has no level
    normalized = normalize_text(message)
    if not normalized:
        return build_distress_result("UNDETERMINED", [])

    # Drop negated matches. This is safe: it only avoids offering an exercise
    matches = find_matches(normalized, DISTRESS_RULES)
    matches = [m for m in matches if not m.get("near_negation")]
    if not matches:
        return build_distress_result("UNDETERMINED", [])

    # The level is the one of the most severe match; all matches are recorded
    matches.sort(key=lambda rule: DISTRESS_LEVELS[rule["level"]]["priority"], reverse=True)
    strongest_rule = matches[0]
    level = strongest_rule["level"]
    rule_ids = [rule["rule_id"] for rule in matches]

    return build_distress_result(level, rule_ids)


_LLM_LEVELS = {"moderate": "MODERATE", "severe": "SEVERE"}  ##< Maps the LLM interpreter label to a classifier level.
_LLM_MIN_CONFIDENCE = 0.6  ##< Lowest LLM confidence needed to use its label.
_PRIORITY = {"UNDETERMINED": 0, "LOW": 1, "MODERATE": 2, "SEVERE": 3}  ##< Order of the levels, to pick the highest.


def combine_distress(regex_level, llm_label=None, llm_confidence=None):
    """
    @brief Combine the rule level and the LLM label into the final level.

    The final level is the highest of the two. From the LLM, only MODERATE
    and SEVERE count, and only with confidence >= _LLM_MIN_CONFIDENCE
    ("low" from the 4B model is too noisy to offer exercises).

    @param regex_level Level from classify_distress().
    @param llm_label Distress label from the LLM, such as "moderate". May be None.
    @param llm_confidence Confidence of the LLM, between 0 and 1. May be None.
    @return The final level: LOW, MODERATE, SEVERE or UNDETERMINED.
    """
    # Start from the rule level; an unknown value becomes UNDETERMINED
    level = regex_level if regex_level in _PRIORITY else "UNDETERMINED"

    # Raise the level only with a usable LLM label, enough confidence and a higher priority
    llm_level = _LLM_LEVELS.get(llm_label)
    if (llm_level and isinstance(llm_confidence, (int, float))
            and not isinstance(llm_confidence, bool)
            and llm_confidence >= _LLM_MIN_CONFIDENCE
            and _PRIORITY[llm_level] > _PRIORITY[level]):
        level = llm_level

    return level
