"""
@file main.py
@brief Diagnostic console of CompAI.

Uses the same ConversationManager and core.engine as the web interface.
With --trace, it shows each stage (rules, interpreter, state).
It does not save messages.

Usage:
    python main.py
    python main.py --trace
    python main.py --rules-only --trace     (simulates Ollama being down)

Console commands: /estado, /nuevo, /trace, /salir.
/siguiente and /detener do the same as the technique buttons on the web.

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
import argparse
import json
from dataclasses import asdict, is_dataclass
from time import perf_counter

from conversation.session import ChatSession
from conversation.manager import ConversationManager
from core.engine import process_message
from distress.classifier import classify_distress
from llm.factory import create_llm_client
from llm.interpreter import parse_interpretation
from safety.support import classify_intent


def _compact(value, max_chars=1200):
    """
    @brief Turn a value into short text to print in the trace.

    @param value Value to print: dataclass, text or any JSON-friendly value.
    @param max_chars Longest text allowed before cutting it.
    @return The value as text. Long text ends with "…".
    """
    # Turn dataclasses into dicts
    if is_dataclass(value):
        value = asdict(value)

    # Cut long text
    if isinstance(value, str):
        return value[:max_chars] + ("…" if len(value) > max_chars else "")

    # Print other values as JSON, or with repr() if that fails
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return repr(value)


def _state(session):
    """
    @brief Summarize the session state for the trace.

    Includes the A2/A3 support state if it exists.

    @param session Current chat session.
    @return A dict with the main state fields.
    """
    support = session.support_state

    # Main session fields
    result = {
        "dialogue_state": session.dialogue_state,
        "safety_action": session.safety_action,
        "safety_locked": session.safety_locked,
        "safety_reason": session.safety_reason,
        "followup_step": session.followup_step,
        "pending_technique": session.pending_technique,
        "active_technique": session.active_technique,
        "technique_step": session.current_step,
        "history_messages": len(session.history),
    }

    # Add the support fields during A2/A3
    if support is not None:
        result["support"] = {
            "action": support.action,
            "kind": support.kind,
            "turn": support.turn,
            "last_q": support.last_q,
            "last_channel": getattr(support, "last_channel", None),
            "last_move": support.log[-1]["move"] if support.log else None,
            "explained": sorted(support.facts),
        }

    return result


class TracedLLM:
    """
    @brief Wrapper of the LLM client that records each call.

    Notes times and results without making extra calls to Ollama.
    """

    def __init__(self, client, entries):
        """
        @brief Wrap an LLM client.

        @param client Real LLM client.
        @param entries List where the trace entries are added.
        """
        ## Real LLM client.
        self.client = client

        ## Shared list of (name, data) trace entries.
        self.entries = entries

        ## Model name shown in the console.
        self.model = getattr(client, "model", "Ollama")

    def interpret(self, messages, schema):
        """
        @brief Call 1 on the real client, recording the time and the validated JSON.

        @param messages Chat messages for the interpreter.
        @param schema JSON schema the reply must follow.
        @return The raw reply of the real client.
        """
        start = perf_counter()
        try:
            # Call the real client and record the parsed result
            raw = self.client.interpret(messages, schema)
            self.entries.append(("LLM.interpret", {
                "seconds": round(perf_counter() - start, 3),
                "parsed": parse_interpretation(raw),
            }))
            return raw
        except Exception as exc:
            # Record the error name and raise it again
            self.entries.append(("LLM.interpret ERROR", {
                "seconds": round(perf_counter() - start, 3),
                "error": type(exc).__name__,
            }))
            raise

    def generate(self, history, message):
        """
        @brief Call 2 on the real client, recording the time and the reply length.

        @param history Previous messages.
        @param message New user message.
        @return The reply text of the real client.
        """
        start = perf_counter()
        try:
            # Call the real client and record the reply length
            result = self.client.generate(history, message)
            self.entries.append(("LLM.generate", {
                "seconds": round(perf_counter() - start, 3),
                "chars": len(result),
            }))
            return result
        except Exception as exc:
            # Record the error name and raise it again
            self.entries.append(("LLM.generate ERROR", {
                "seconds": round(perf_counter() - start, 3),
                "error": type(exc).__name__,
            }))
            raise


class DiagnosticRunner:
    """
    @brief Runs the real ConversationManager from the console.

    With trace=True it prints each stage of the turn.
    """

    def __init__(self, llm, trace=False):
        """
        @brief Create the runner with a new session.

        @param llm LLM client. None means rules-only mode.
        @param trace True to print the trace of each turn.
        """
        ## True while the trace is printed.
        self.trace = trace

        ## Trace entries of the current turn.
        self.entries = []

        ## Traced LLM client, or None in rules-only mode.
        self.llm = TracedLLM(llm, self.entries) if llm is not None else None

        ## Current chat session.
        self.session = ChatSession()

        ## Real manager, with the traced engine.
        self.manager = ConversationManager(llm_client=self.llm, safety_engine=self._engine)

    def _engine(self, message, llm_client=None, history=None):
        """
        @brief Call the real engine and note its decision in the trace.

        It does not copy or reimplement the safety decisions.

        @param message Text written by the user.
        @param llm_client LLM client passed by the manager.
        @param history Last messages passed by the manager.
        @return The EngineResult of the real engine.
        """
        started = perf_counter()
        result = process_message(message, llm_client=llm_client, history=history)

        # Record the rule result and the final engine decision
        if self.trace:
            details = result.details or {}
            decision_trace = details.get("trace") or {}
            rules = decision_trace.get("rules") or {}
            self.entries.append(("RiskDetector", {
                "action": rules.get("action"),
                "risk_level": rules.get("risk_level"),
                "triggered_rules": rules.get("triggered_rules"),
            }))
            self.entries.append(("Interpreter + Engine", {
                "action": result.action,
                "risk_level": result.risk_level,
                "source": result.source,
                "requires_clarification": result.requires_clarification,
                "llm_signals": decision_trace.get("llm"),
                "allow_llm": result.allow_llm,
                "seconds": round(perf_counter() - started, 3),
            }))

        return result

    def run(self, message, expected=None):
        """
        @brief Process a message and print the reply and the trace.

        @param message Text written by the user.
        @param expected Optional expected action, compared with the result.
        @return The response dict of the manager.
        """
        # Start a fresh trace and save the state before the turn
        self.entries.clear()
        before = _state(self.session)
        started = perf_counter()

        # Add separate diagnostics before the manager runs
        if self.trace:
            distress = classify_distress(message)
            self.entries.append(("Distress (diagnóstico separado)", {
                "level": distress.get("distress_level"),
                "note": "El gestor también lo calcula al responder en A0",
            }))
            if self.session.safety_action in ("A2", "A3"):
                self.entries.append(("Support.Intent (reglas)", {
                    "label": classify_intent(message)[0],
                    "note": "Diagnóstico antes de considerar el contexto de SupportState",
                }))

        # Run the real manager
        response = self.manager.handle_message(self.session, message)
        elapsed = perf_counter() - started

        # Print the reply and a summary line
        print("\nCompAI:", response["message"])
        print(f"\n[Resultado] fuente={response['source']} | acción={response['safety_action']} | "
              f"estado={response['dialogue_state']} | {elapsed:.3f}s")

        # Compare with the expected action, if given
        if expected:
            status = "OK" if response["safety_action"] == expected else "DIFERENTE"
            print(f"[Esperado] {expected} -> {status}")

        # Print the trace entries and the state before and after
        if self.trace:
            for name, payload in self.entries:
                print(f"  [{name}] {_compact(payload)}")
            print("  [Estado antes]", _compact(before))
            print("  [Estado después]", _compact(_state(self.session)))

        print()
        return response

    def button(self, action):
        """
        @brief Simulate the technique buttons in the console.

        @param action "next" calls next_step(); any other value calls stop_exercise().
        @return The response dict, or None if there is no active technique.
        """
        # Pick the handler that matches the button
        handler = self.manager.next_step if action == "next" else self.manager.stop_exercise
        response = handler(self.session)

        # No active technique: nothing to do
        if response is None:
            print("\n[Sin técnica activa]\n")
            return None

        print("\nCompAI:", response["message"])
        print(f"\n[Resultado] fuente={response['source']} | estado={response['dialogue_state']}\n")
        return response

    def reset(self):
        """
        @brief Start a new session, with empty history and no protocols.
        """
        self.session = ChatSession()
        print("Nueva sesión: historial, protocolos y técnicas reiniciados.\n")


def main(argv=None):
    """
    @brief Read the arguments and run the interactive loop.

    @param argv Command-line arguments. None uses sys.argv.
    """
    # Read the command-line options
    parser = argparse.ArgumentParser(description="Terminal de diagnóstico CompAI")
    parser.add_argument("--trace", action="store_true", help="Mostrar salidas de cada etapa")
    parser.add_argument("--rules-only", action="store_true",
                        help="Simular indisponibilidad de Ollama (modo conservador A1+)")
    args = parser.parse_args(argv)

    # Create the LLM client unless rules-only mode was requested
    llm = None
    if not args.rules_only:
        try:
            llm = create_llm_client()
        except (ValueError, ImportError) as exc:
            print(f"Advertencia: Ollama no disponible ({type(exc).__name__})")  # Continue without LLM

    # Create the runner and print the header
    runner = DiagnosticRunner(llm, trace=args.trace)
    print("CompAI | diagnóstico académico; no usar para atención real.")
    print("Comandos: /estado, /nuevo, /trace, /siguiente, /detener, /salir")
    print("Modelo:", runner.llm.model if runner.llm else "Sin cliente (modo conservador)")

    # Read messages until the user exits
    try:
        while True:
            message = input("Usuario: ").strip()

            # Exit command
            if message.lower() in {"/salir", "salir", "exit"}:
                break

            # Start a new session
            if message == "/nuevo":
                runner.reset()
                continue

            # Print the session state
            if message == "/estado":
                print(_compact(_state(runner.session)))
                continue

            # Technique buttons
            if message in ("/siguiente", "/detener"):
                runner.button("next" if message == "/siguiente" else "stop")
                continue

            # Turn the trace on or off
            if message == "/trace":
                runner.trace = not runner.trace
                print("Trazas:", "activadas" if runner.trace else "desactivadas")
                continue

            # Any other non-empty text is a user message
            if message:
                runner.run(message)
    except (EOFError, KeyboardInterrupt):
        print("\nFin de la sesión.")


if __name__ == "__main__":
    main()
