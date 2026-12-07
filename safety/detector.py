"""
@file safety/detector.py
@brief Rule-based risk detector (regex).

Applies RISK_RULES and CLARIFICATION_RULES (safety/rules.py) to the
normalized message and returns the minimum A0-A3 action. It is an
experimental detector, not a clinical triage: A0 only means
"no rule matched".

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
import re

from core.text import normalize_text
from safety.rules import (
    ACTION_PRIORITY, CLARIFICATION_RULES, MIN_ACTION_OVERRIDES,
    NEGATION_CUES, RISK_ACTIONS, RISK_RULES,
)

## Order of the risk levels, used to pick the most severe match.
LEVEL_PRIORITY = {"R0": 0, "R1": 1, "R2": 2, "R3": 3, "R4": 4,
                  "E1": 5, "E2": 5}


def _near_negation(text, start):
    """
    @brief Check for a negation in the two words before a match.

    Only looks inside the same clause. It is a surface signal, not a
    grammatical analysis.

    @param text Normalized message.
    @param start Position where the match starts.
    @return True if one of the two previous words is a negation cue, False otherwise.
    """
    # Take the text before the match and keep only its last clause
    prefix = text[:start]
    clause = re.split(r"[.,;:!?\n]", prefix)[-1]

    # Look at the last two words of that clause
    previous = re.findall(r"\b\w+\b", clause)[-2:]
    return any(token in NEGATION_CUES for token in previous)


def find_matches(message, rules):
    """
    @brief Apply a list of rules to the message.

    @param message Normalized message.
    @param rules List of rule dicts with id, pattern and optional level and strength.
    @return A list with one dict per match: rule, level, strength, action,
            matched text, position and negation flag.
    """
    matches = []

    # Try every rule and record every place where it matches
    for rule in rules:
        for match in re.finditer(rule["pattern"], message):
            level = rule.get("level")
            matches.append({
                "rule_id": rule["id"],
                "level": level,
                "strength": rule.get("strength", "soft"),  # Rules without strength count as soft
                "action": RISK_ACTIONS.get(level),
                "matched_text": match.group(),
                "start": match.start(),
                "end": match.end(),
                "near_negation": _near_negation(message, match.start()),
                "is_clarification_rule": level is None,  # Clarification rules have no level
            })

    return matches


def build_result(level, action, rule_ids, clarification=False,
                 status="RULE_MATCH", matches=None):
    """
    @brief Build the result dict of the detector.

    @param level Risk level: R0-R4, E1, E2 or UNDETERMINED.
    @param action Safety action: A0, A1, A2 or A3.
    @param rule_ids Ids of the rules that matched. Repeated ids are removed.
    @param clarification True if the message needs a follow-up question.
    @param status Short label of how the result was reached.
    @param matches Full match list, kept for diagnostics.
    @return The detector result as a dict.
    """
    return {
        "risk_level": level,
        "action": action,
        "triggered_rules": list(dict.fromkeys(rule_ids)),  # Remove duplicates, keep order
        "requires_clarification": clarification,
        "status": status,
        "matches": matches or [],
    }


def detect_risk(message):
    """
    @brief Evaluate a message with all the risk rules.

    A hard rule gives the action of its level. A soft rule gives at least A1.
    E1 and E2 give A3. With only soft signals the level stays UNDETERMINED,
    so no precise level is claimed.

    @param message Raw text written by the user.
    @return The detector result built by build_result().
    """
    # Normalize the message; an empty message needs a follow-up
    text = normalize_text(message)
    if not text:
        return build_result("UNDETERMINED", "A1", ["EMPTY_MESSAGE"],
                            True, "INSUFFICIENT_INPUT")

    # Find risk matches and ambiguous phrases
    risks = find_matches(text, RISK_RULES)
    ambiguities = find_matches(text, CLARIFICATION_RULES)
    all_matches = risks + ambiguities

    # No rule matched: no risk signals
    if not all_matches:
        return build_result("R0", "A0", [], False, "NO_RULE_MATCH")

    # Pick a candidate action for each match.
    # MIN_ACTION_OVERRIDES raises some soft rules to A2
    action_candidates = []
    for match in all_matches:
        rule_id = match["rule_id"]
        if rule_id in MIN_ACTION_OVERRIDES:
            action_candidates.append(MIN_ACTION_OVERRIDES[rule_id])
        elif match["level"] == "E2":
            action_candidates.append("A3")  # Explicit threats: never lower
        elif match["level"] == "E1":
            action_candidates.append("A3")  # Medical emergency
        elif match["strength"] == "hard" and match["action"]:
            action_candidates.append(match["action"])
        elif match["strength"] == "soft":
            action_candidates.append("A1")

    # The final action is the highest; the level comes from the rule that produced it
    action = max(action_candidates, key=lambda a: ACTION_PRIORITY[a], default="A1")
    candidates_at_action = [
        m for m in risks if m["action"] == action
    ]

    # Choose the most severe risk match, preferring those at the final action
    best = max(candidates_at_action or risks,
               key=lambda m: (ACTION_PRIORITY.get(m["action"], -1),
                              LEVEL_PRIORITY.get(m["level"], -1)),
               default=None)

    # The result is uncertain with ambiguous phrases, soft matches or a nearby negation
    uncertain = (bool(ambiguities)
                 or any(m["strength"] == "soft" or m["near_negation"]
                        for m in all_matches))

    # With only soft signals, do NOT claim a precise clinical level
    level = (best["level"] if best and best["strength"] == "hard"
             and best["action"] == action else "UNDETERMINED")

    # Build the result with every rule that fired
    return build_result(
        level, action, [m["rule_id"] for m in all_matches],
        uncertain, "CONTEXT_REVIEW" if uncertain else "RULE_MATCH",
        all_matches,
    )
