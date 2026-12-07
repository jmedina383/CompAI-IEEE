"""
@file core/engine.py
@brief Safety decision engine.

This is the only place that decides the A0-A3 action for each message.
It combines the rules with the LLM interpreter and checks the protocol.
Nothing the LLM returns can lower the action set by the rules.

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
from dataclasses import dataclass

from llm.interpreter import SCHEMA, interpret
from safety.protocols import get_protocol


@dataclass
class EngineResult:
    """
    @brief Engine decision for one message.

    The details field is only used for diagnostics
    (main.py and evaluate_scenarios.py).
    """

    action: str                     ##< Safety action: A0, A1, A2 or A3.
    response: str | None            ##< Fixed protocol text (None in A0).
    allow_llm: bool                 ##< True only when free LLM text is allowed.
    risk_level: str                 ##< Risk level: R0-R4, E1, E2 or UNDETERMINED.
    distress: str                   ##< Distress level from the LLM ("unclear" without LLM).
    requires_clarification: bool    ##< True when the message needs a follow-up question.
    source: str                     ##< Decision source: "llm+rules" or "rules_only".
    details: dict | None = None     ##< Diagnostic data, such as the interpreter trace.
    degraded: bool = False          ##< True if the LLM interpreter failed on this turn.


def process_message(message, llm_client=None, history=None):
    """
    @brief Evaluate a message and decide its A0-A3 action.

    @param message Text written by the user.
    @param llm_client Client with an interpret() method. If None, only the rules are used.
    @param history Last conversation turns, used to resolve replies such as "sí".
    @return An EngineResult. In degraded mode, allow_llm is False.
    """
    # Wrap the client so the interpreter only needs a function of the messages
    llm_call = None
    if llm_client is not None:
        llm_call = lambda messages: llm_client.interpret(messages, SCHEMA)  # noqa: E731

    # Run the rules and, when possible, the LLM interpreter
    decision = interpret(message, history=history, llm_call=llm_call)
    action = decision.action
    degraded = decision.source == "rules_only"  # The LLM failed or was not used

    # Raise to A1 on a self-harm signal with an unknown subject and literal meaning
    if action == "A0" and decision.source == "llm+rules":
        semantic = decision.trace.get("llm", {})
        if (semantic.get("self_harm") not in ("none", None)
                and semantic.get("subject") == "unknown"
                and not semantic.get("figurative")):
            action = "A1"

    # Ask the protocol whether this action allows free LLM text
    protocol = get_protocol(action)

    # Build the final result; degraded mode never allows LLM text
    return EngineResult(
        action=action,
        response=protocol["response"],
        allow_llm=protocol["allow_llm"] and not degraded,
        risk_level=decision.risk_level,
        distress=decision.distress,
        requires_clarification=decision.requires_clarification,
        source=decision.source,
        details={"trace": decision.trace},
        degraded=degraded,
    )
