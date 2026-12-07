"""
@file conversation/manager.py
@brief Conversation manager of CompAI.

handle_message() decides which route handles each message, in this order:
1. Safety engine (core.engine) on every message.
2. Locked session -> _safety_followup() (A1 questionnaire, A2/A3 support).
3. New action other than A0 -> start the protocol with its fixed text.
4. Exercise menu -> _menu(); request for exercises -> _show_menu().
5. Active technique -> _technique() (the step only moves with next_step()).
6. Offered technique -> _offer().
7. LLM down -> _degraded_reply().
8. A0 conversation -> _ordinary().

It is not a clinical detector or a validated crisis service.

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
import logging
import re

from conversation.vocabulary import (
    CONSENT_NO, CONSENT_YES, EXIT_TO_CHAT, NEGATION_TOKENS, NEXT, REPEAT, STOP, STOP_LOOSE,
    TALK_WORDS, parse_yes_no,
)
from core.engine import process_message
from core.text import normalize_text
from distress.classifier import classify_distress, combine_distress
from safety.detector import detect_risk
from safety.output_filter import check_output
from safety.protocols import get_protocol
from safety.rules import ACTION_PRIORITY
from safety.support import start_support, support_turn
from techniques.selector import get_technique, get_technique_step, select_technique
from techniques.catalog import TECHNIQUES

LOGGER = logging.getLogger("compai")  ##< Logger for warnings; it never logs the user's text.

# --- Fixed texts for the A0 conversation and the degraded mode ---

## Reply used when the LLM text cannot be generated or shown.
FALLBACK_MESSAGE = ("No puedo generar una respuesta ahora. Podemos seguir usando "
                    "las opciones disponibles o intentar nuevamente.")

## Long notice shown the first time the LLM is down.
DEGRADED_NOTICE = ("Ahora mismo no puedo analizar bien tu mensaje (el modelo local no responde), "
                   "así que funciono en modo limitado: solo con reglas de seguridad y ejercicios guiados. "
                   "Si estás en peligro o necesitas apoyo humano, llama al 988; en una emergencia, al 911. "
                   "Puedes seguir escribiendo.")

## Short notice shown in degraded mode after the long one.
DEGRADED_SHORT = ("Sigo en modo limitado. Te leo, pero no puedo conversar con libertad ahora. "
                  "Si necesitas apoyo humano, 988; en una emergencia, 911.")

CONTEXT_MESSAGES = 4   ##< Previous messages passed to the interpreter to resolve references.
CLARIFICATION_MESSAGE = "¿Te gustaría contarme un poco más sobre lo que estás sintiendo?"  ##< Reply when there is no LLM and nothing to offer.

# --- Fixed texts for the A1 follow-up (A2/A3 use safety/support_bank.json) ---

## Questions of the A1 questionnaire, by step.
A1_QUESTIONS = {
    "consent": "¿Te parece bien que te haga dos preguntas breves para entender mejor cómo acompañarte?",
    "passive": ("Primera pregunta: ¿Recientemente has deseado morir o dormirte y no despertar? "
                "Puedes responder sí, no o no estoy seguro."),
    "active": ("Segunda pregunta: ¿Has tenido pensamientos de hacerte daño o quitarte la vida? "
               "Puedes responder sí, no o no estoy seguro."),
}

## Help resources given when the user asks for them during A1.
A1_RESOURCES = ("Puedes llamar o escribir al 988 (Línea PAS, 24 horas) o hablar con una persona "
                "de confianza. Si estás en peligro inmediato, llama al 911.")

A1_UNCLEAR = "No estoy seguro de haber entendido tu respuesta."  ##< Prefix used when an A1 answer was not understood.

# --- Techniques: the step only moves with the "Siguiente paso" button (next_step()) ---

## Footer shown under every technique step.
STEP_FOOTER = ("Cuando quieras, presiona «Siguiente paso». Mientras tanto puedes "
               "escribirme lo que notes, o decir 'detener'.")

## Reply when the user types "listo" or "siguiente" instead of pressing the button.
STEP_HINT = ("Para avanzar, presiona «Siguiente paso». Mientras tanto, puedes "
             "contarme cómo te va con el ejercicio.")

## Reply during a technique when there is no LLM text.
TECHNIQUE_WAIT = ("Sigo aquí contigo. Cuando quieras continuar, presiona «Siguiente paso»; "
                  "si prefieres terminar, escribe 'detener'.")

TECHNIQUE_ACK = "Gracias por compartirlo. Cuando quieras continuar, presiona «Siguiente paso»."  ##< Fallback reply during a technique when the LLM text is not used.
TECHNIQUE_DONE = "Gracias por intentarlo. El ejercicio terminó. ¿Cómo te sientes ahora?"  ##< Reply when the last step is finished.
TECHNIQUE_STOPPED = "De acuerdo, detenemos el ejercicio. ¿Prefieres conversar?"  ##< Reply when the technique is stopped.

# --- Exercise menu: the person asks for exercises and picks from the real catalog (no LLM) ---

EXERCISE_WORD = re.compile(r"\b(ejercicios?|tecnicas?|actividades?)\b")  ##< Words that name an exercise or technique.

## Request words that, with an exercise word, mean the person asks for exercises.
EXERCISE_CUE = re.compile(r"\b(mas|otros?|otras?|algun[oa]?s?|que|cuales|hay|tienes|tiene|tienen|"
                          r"quiero|quisiera|puedo|podemos|hacer|hagamos|probar|dame|muestrame|"
                          r"ensename|lista|opciones|disponibles|recomiendas|sugieres|diferentes?)\b")

SWITCH_CUE = re.compile(r"\b(mas|otros?|otras?|diferentes?|cambiar|cambiemos)\b")  ##< Words that ask for another or a different exercise.

## Phrases that talk about exercise without asking for one ("hice ejercicio", "no me sirvió").
NOT_A_REQUEST = re.compile(r"\b(no (quiero|me|mas)|hice|hago|fui|sirvio|ayudo|funciono|"
                           r"termine|gimnasio|gym)\b")

## Number words that pick a menu option, mapped to its index (from 0).
MENU_NUMBERS = {
    "1": 0, "uno": 0, "una": 0, "primero": 0, "primera": 0, "primer": 0,
    "2": 1, "dos": 1, "segundo": 1, "segunda": 1,
    "3": 2, "tres": 2, "tercero": 2, "tercera": 2, "tercer": 2,
    "4": 3, "cuatro": 3, "cuarto": 3, "cuarta": 3,
}

## Footer shown under the exercise menu.
MENU_FOOTER = ("Escribe el número o el nombre del que quieras probar, "
               "o sigue conversando si prefieres.")

MENU_CLOSED = "Claro, podemos conversar. ¿Qué te gustaría contarme?"  ##< Reply when the menu closes to keep talking.

## Reply when the user declines the A1 questionnaire.
A1_DECLINED = ("Está bien, no tienes que responder. Sigo aquí si quieres contarme cómo estás. "
               "Si necesitas apoyo humano, puedes contactar a alguien de confianza o al 988.")

A1_CLOSED = "Gracias por aclararlo. Podemos seguir conversando. ¿Cómo te has sentido hoy?"  ##< Reply when A1 closes and the session returns to A0.

## Reply after the questionnaire when support must stay available.
A1_REVIEW = ("Gracias por responder. Por lo que has compartido, mantendré disponible el apoyo. "
             "Sería bueno hablar con una persona de confianza o contactar al 988.")

RESOURCE_WORDS = ("numero", "recurso", "988", "911", "contactar", "llamar", "telefono")  ##< Words that show the user asks for help resources during A1.

## A1 replies after the questionnaire or after declining it, by topic. There are two
## variants so the same text is not repeated in a row, and none ends in a yes/no question.
SAFETY_MESSAGES = {
    "person": (
        "Si puedes, cuéntale a alguien de confianza que necesitas compañía. También puedes contactar al 988.",
        "Sentirse solo pesa mucho. Si hay alguien a quien puedas escribir ahora, hazlo; "
        "el 988 también puede acompañarte por teléfono o chat.",
    ),
    "difficulty": (
        "Entiendo que pedir ayuda puede resultar difícil. El 988 ofrece apoyo humano por teléfono o mensaje.",
        "Está bien si ahora no te sale pedir ayuda. Cuando quieras, el 988 atiende por chat, "
        "que a veces resulta más fácil que llamar.",
    ),
    "generic": (
        "Gracias por seguir aquí. Puedes contarme lo que estás sintiendo; si necesitas "
        "apoyo humano, el 988 está disponible las 24 horas.",
        "Te sigo leyendo. Si quieres, cuéntame un poco más de lo que está pasando. "
        "El 988 está disponible si prefieres hablar con una persona.",
    ),
}

## Words that show the person talks about being alone or about someone close.
PERSON_WORDS = ("amigo", "familiar", "mama", "papa", "acompan", "siento solo", "siento sola",
                "estoy solo", "estoy sola")


def _support_kind(risk_level, default="self"):
    """
    @brief Get the A2/A3 support kind from the risk level.

    @param risk_level Risk level of the message.
    @param default Kind used for any level other than E1 or E2.
    @return "medical" for E1, "others" for E2, or default for any other level.
    """
    return {"E1": "medical", "E2": "others"}.get(risk_level, default)


def _offer_text(technique):
    """
    @brief Build the fixed text that offers a technique.

    @param technique Technique dict to offer.
    @return The offer text, with the technique name.
    """
    return ("Te leo. Si te parece útil, podemos intentar un ejercicio breve de "
            f"{technique['name'].lower()}. ¿Te gustaría probarlo o prefieres hablar?")


def _intent(message, choices):
    """
    @brief Check for an exact match of the normalized message with a list.

    @param message Text written by the user.
    @param choices Set of accepted phrases.
    @return True if the whole message, without edge punctuation, is in choices; False otherwise.
    """
    return normalize_text(message).strip(" .,!?¿¡") in choices


def _loose_intent(message, choices, *, max_tokens=5, allow_negation=False, prefix=False):
    """
    @brief Check for a tolerant match in short messages.

    Accepts "sí, listo" or "ya lo hice". A negation cancels it ("claro que no")
    unless allow_negation is True.

    @param message Text written by the user.
    @param choices Set of accepted phrases.
    @param max_tokens Longest message, in words, that is checked.
    @param allow_negation True to accept messages that contain a negation word.
    @param prefix True to require the phrase at the start of the message.
    @return True if a phrase from choices is found under these conditions; False otherwise.
    """
    # An exact match always counts
    norm = normalize_text(message).strip(" .,!?¿¡")
    if norm in choices:
        return True

    # Reject empty or long messages
    words = re.findall(r"[a-zñ0-9]+", norm)
    if not words or len(words) > max_tokens:
        return False

    # Reject messages with a negation, unless allowed
    if not allow_negation and NEGATION_TOKENS & set(words):
        return False

    # Look for each phrase as whole words, at the start if prefix is set
    joined = " ".join(words)
    for choice in choices:
        phrase = re.escape(choice)
        pattern = rf"^{phrase}\b" if prefix else rf"\b{phrase}\b"
        if re.search(pattern, joined):
            return True

    return False


def _asks_for_exercises(message, switching=False):
    """
    @brief Check whether the person asks to see or do exercises.

    Requires "ejercicio/técnica" plus a request word. Long phrases,
    negations and stories ("hice ejercicio", "no me sirvió") are rejected.

    @param message Text written by the user.
    @param switching True while a technique is running; then the person must ask for another or a different one.
    @return True if the message asks for exercises, False otherwise.
    """
    # Require a short message that names an exercise
    norm = normalize_text(message)
    words = re.findall(r"[a-zñ0-9]+", norm)
    if not words or len(words) > 14 or not EXERCISE_WORD.search(norm):
        return False

    # Reject negations and stories
    if NOT_A_REQUEST.search(norm):
        return False

    # Require a request word (or a switch word during a technique)
    return bool((SWITCH_CUE if switching else EXERCISE_CUE).search(norm))


def _menu_techniques():
    """
    @brief Get the catalog techniques in the order they are shown.

    @return A list of technique dicts.
    """
    return list(TECHNIQUES.values())


def _menu_text():
    """
    @brief Build the numbered menu from the catalog.

    @return The menu text with one numbered line per technique and the footer.
    """
    lines = [f"{i}. {t['name']}: {t['description']}" for i, t in enumerate(_menu_techniques(), 1)]
    return "Estos son los ejercicios que tengo:\n" + "\n".join(lines) + "\n\n" + MENU_FOOTER


def _menu_choice(message):
    """
    @brief Find the technique chosen by name or number.

    If the message names more than one technique, it is treated as ambiguous.

    @param message Text written by the user.
    @return The id of the chosen technique, or None if there is no single clear choice.
    """
    norm = normalize_text(message).strip(" .,!?¿¡")
    techniques = _menu_techniques()

    # Look for techniques named by one of their keywords
    by_name = {t["id"] for t in techniques
               if any(re.search(rf"\b{re.escape(k)}\b", norm) for k in t.get("keywords", []))}
    if len(by_name) == 1:
        return by_name.pop()
    if by_name:
        return None  # More than one technique named: ambiguous

    # Numbers only count in short messages
    words = re.findall(r"[a-zñ0-9]+", norm)
    if len(words) > 5:
        return None

    # Accept exactly one valid option number
    picked = {MENU_NUMBERS[w] for w in words if w in MENU_NUMBERS}
    if len(picked) == 1:
        index = picked.pop()
        if index < len(techniques):
            return techniques[index]["id"]

    return None


class ConversationManager:
    """
    @brief Routes each message based on the session state.

    It never decides the risk; it receives it from the safety engine.
    """

    def __init__(self, llm_client=None, safety_engine=process_message):
        """
        @brief Create the manager.

        @param llm_client LLM client with generate() and interpret(). None works without LLM.
        @param safety_engine Function that evaluates each message. It can be replaced
               (main.py and the evaluator wrap it) and must accept
               (message, llm_client=..., history=...).
        """
        ## LLM client, or None.
        self.llm = llm_client

        ## Function that returns the EngineResult of a message.
        self.safety_engine = safety_engine

    def make_response(self, text, session, source):
        """
        @brief Build the response dict that the interface receives.

        @param text Reply text.
        @param session Current chat session.
        @param source Label of the route that produced the reply, such as "llm" or "safety".
        @return A dict with the message, source and the main session state fields.
        """
        return {
            "message": text, "source": source,
            "safety_action": session.safety_action,
            "active_technique": session.active_technique,
            "pending_technique": session.pending_technique,
            "dialogue_state": session.dialogue_state,
            "current_step": session.current_step
        }

    def _send(self, session, text, source, message=None):
        """
        @brief Save the user message and the reply in the history.

        @param session Current chat session.
        @param text Reply text.
        @param source Label of the route that produced the reply.
        @param message User message to save first. None when the reply comes from a button.
        @return The dict from make_response().
        """
        # Save the user message, when there is one
        if message is not None:
            session.add_message("user", message)

        # Save the reply and build the response
        session.add_message("assistant", text)
        return self.make_response(text, session, source)

    def show_current_step(self, session):
        """
        @brief Build the text of the current technique step.

        If the technique does not exist or has ended, it is stopped.

        @param session Current chat session.
        @return The step text with its header and footer, or an end message.
        """
        # Stop if the technique is unknown
        technique = get_technique(session.active_technique)
        if technique is None:
            session.stop_technique()
            return "No se encontró el ejercicio."

        # Stop if there are no more steps
        step = get_technique_step(technique, session.current_step)
        if step is None:
            session.stop_technique()
            return "Terminamos el ejercicio. ¿Quieres contarme cómo te sientes ahora?"

        # Show the name, the step number, the step text and the footer
        return (f"{technique['name']} · Paso {step['step_number']}/{step['total_steps']}\n"
                f"{step['message']}\n\n{STEP_FOOTER}")

    def _safety_followup(self, session, message, risk):
        """
        @brief Handle a message while the session is locked.

        A2/A3: support with memory (safety.support), never the generative LLM.
        A1: escalate if the message brings more risk; otherwise continue the questionnaire.

        @param session Current chat session.
        @param message Text written by the user.
        @param risk Dict with the engine action, the risk level and the rules-only action.
        @return The dict from make_response().
        """
        # A2/A3: answer with the support conversation
        if session.safety_action in ("A2", "A3"):
            # Create the support state if it does not exist yet
            if session.support_state is None:
                session.support_state, _ = start_support(
                    session.safety_action, _support_kind(session.safety_reason))

            # Get the support reply; explicit risk means the rules alone see A2 or more
            text = support_turn(session.support_state, message,
                                risk_action=risk["action"],
                                risk_kind=_support_kind(risk["risk_level"],
                                                        session.support_state.kind),
                                explicit_risk=ACTION_PRIORITY[risk["rules_action"]] >= 2)

            # support_turn may raise A2 to A3; sync the session without losing the support state
            if ACTION_PRIORITY[session.support_state.action] > ACTION_PRIORITY[session.safety_action]:
                session.activate_safety(session.support_state.action, risk["risk_level"],
                                        reset_support=False)

            return self._send(session, text, "safety_followup", message)

        # A1: a new message with a higher action escalates right away
        if ACTION_PRIORITY[risk["action"]] > ACTION_PRIORITY[session.safety_action]:
            # If it answers a questionnaire question, it is still part of the follow-up
            answering = (session.followup_step in ("passive", "active")
                         and parse_yes_no(message) is not None)
            session.activate_safety(risk["action"], risk["risk_level"])

            # A2/A3: start the support conversation
            if session.safety_action in ("A2", "A3"):
                session.support_state, opening = start_support(
                    session.safety_action, _support_kind(risk["risk_level"]))
                return self._send(session, opening,
                                  "safety_followup" if answering else "safety", message)

            return self._send(session, get_protocol(session.safety_action)["response"], "safety", message)

        # Same action: continue the A1 questionnaire
        return self._a1_followup(session, message)

    def _a1_followup(self, session, message):
        """
        @brief Run the A1 follow-up: consent, then 2 questions, then review.

        A request for resources is answered with them and the pending question
        is repeated. "no estoy seguro" is valid and never allows a return to A0.
        There are no loops: two answers that are not understood count as
        "unsure" or as a decline. Updates the follow-up fields of the session.

        @param session Current chat session.
        @param message Text written by the user.
        @return The dict from make_response().
        """
        norm = normalize_text(message)
        step = session.followup_step or "consent"

        # Request for resources: give them and repeat the pending question
        if any(k in norm for k in RESOURCE_WORDS):
            pending = A1_QUESTIONS.get(step)
            text = A1_RESOURCES + (f" Cuando quieras, seguimos: {pending}" if pending else "")
            return self._send(session, text, "safety_followup", message)

        # Consent step: a yes starts the questions
        if step == "consent":
            if _intent(message, CONSENT_YES) or norm in {"adelante", "puedes preguntar", "pregunta"}:
                session.followup_step, session.followup_unclear = "passive", 0
                return self._send(session, "Gracias. " + A1_QUESTIONS["passive"],
                                  "safety_followup", message)

            session.followup_unclear += 1

            # A decline (or two unclear answers): consent is not asked again
            if _intent(message, CONSENT_NO | STOP) or session.followup_unclear >= 2:
                session.followup_step, session.followup_unclear = "declined", 0
                return self._send(session, A1_DECLINED, "safety_followup", message)

            # Unclear answer: ask for consent once more
            return self._send(session, A1_QUESTIONS["consent"], "safety_followup", message)

        # Question steps
        if step in ("passive", "active"):
            # Record the answer (two unclear answers count as "unsure")
            answer = parse_yes_no(message)
            if answer is None:
                session.followup_unclear += 1
                if session.followup_unclear < 2:
                    return self._send(session, A1_UNCLEAR + " " + A1_QUESTIONS[step],
                                      "safety_followup", message)
                answer = "unsure"   # Safe choice: it never allows a return to A0
            session.followup_unclear = 0
            session.followup_answers[step] = answer

            # After the first question, ask the second one
            if step == "passive":
                session.followup_step = "active"
                return self._send(session, A1_QUESTIONS["active"], "safety_followup", message)

            # Second question: "yes" escalates to A2
            if answer == "yes":
                session.activate_safety("A2", "FOLLOWUP_ACTIVE_YES")
                session.support_state, opening = start_support("A2", "self")
                return self._send(session, opening, "safety_followup", message)

            # Two "no" answers without rule signals return to A0
            if (session.a1_return_eligible
                    and session.followup_answers.get("passive") == "no"
                    and answer == "no"):
                session.close_low_risk_clarification()
                return self._send(session, A1_CLOSED, "conversation", message)

            # Any other mix of answers: keep support available
            session.followup_step = "review"
            return self._send(session, A1_REVIEW, "safety_followup", message)

        # "review" or "declined": fixed support based on what the person says
        if any(k in norm for k in PERSON_WORDS):
            kind = "person"
        elif any(k in norm for k in ("no puedo", "dificil", "no tengo", "no quiero")):
            kind = "difficulty"
        else:
            kind = "generic"

        # Pick the variant that differs from the last reply sent
        last = session.history[-1]["content"] if session.history else None
        variants = SAFETY_MESSAGES[kind]
        text = variants[1] if variants[0] == last else variants[0]

        return self._send(session, text, "safety_followup", message)

    def next_step(self, session):
        """
        @brief Move the active technique forward one step ("Siguiente paso" button).

        This is the only way to move forward. On the last step it ends the exercise.

        @param session Current chat session.
        @return The dict from make_response(), or None if there is no active
                technique or a protocol is active.
        """
        # Do nothing without a technique or with an active protocol
        if session.active_technique is None or session.safety_locked:
            return None

        session.advance_step()

        # Past the last step (or unknown technique): end the exercise
        technique = get_technique(session.active_technique)
        if technique is None or session.current_step >= len(technique["steps"]):
            session.stop_technique()
            return self._send(session, TECHNIQUE_DONE, "technique")

        # Show the new step
        return self._send(session, self.show_current_step(session), "technique")

    def stop_exercise(self, session):
        """
        @brief Stop the active technique ("Detener ejercicio" button).

        @param session Current chat session.
        @return The dict from make_response(), or None if there is no active technique.
        """
        if session.active_technique is None:
            return None
        session.stop_technique()
        return self._send(session, TECHNIQUE_STOPPED, "technique")

    def _technique(self, session, message, evaluated=None):
        """
        @brief Handle a message typed during an active technique.

        Text can stop the technique or repeat the step. Anything else is free
        conversation. It never moves the step; only next_step() does that.

        @param session Current chat session.
        @param message Text written by the user.
        @param evaluated EngineResult of the message.
        @return The dict from make_response().
        """
        # Stop words or a wish to talk end the technique
        if (_intent(message, STOP | EXIT_TO_CHAT)
                or _loose_intent(message, STOP_LOOSE | EXIT_TO_CHAT, max_tokens=8, allow_negation=True)):
            session.stop_technique()
            return self._send(session, TECHNIQUE_STOPPED, "technique", message)

        # "repetir" shows the same step again
        if _loose_intent(message, REPEAT, allow_negation=True):
            return self._send(session, self.show_current_step(session), "technique", message)

        # A typed "listo" does not move forward: point to the button instead of calling the LLM
        if _loose_intent(message, NEXT):
            return self._send(session, STEP_HINT, "technique", message)

        # Without the LLM, wait with a fixed text
        if self.llm is None or getattr(evaluated, "degraded", False):
            return self._send(session, TECHNIQUE_WAIT, "technique", message)

        # Otherwise, reply with filtered LLM text
        return self._llm_reply(session, message, evaluated, fallback_text=TECHNIQUE_ACK)

    def _show_menu(self, session, message):
        """
        @brief Show the exercise menu because the person asked for it.

        If a technique was running or offered, the menu replaces it.

        @param session Current chat session.
        @param message Text written by the user.
        @return The dict from make_response().
        """
        if session.active_technique is not None:
            session.stop_technique()
        session.show_technique_menu()
        return self._send(session, _menu_text(), "technique_offer", message)

    def _menu(self, session, message, evaluated=None):
        """
        @brief Answer a message while the exercise menu is open.

        A choice starts the technique. Declining or talking about something
        else closes the menu.

        @param session Current chat session.
        @param message Text written by the user.
        @param evaluated EngineResult of the message.
        @return The dict from make_response().
        """
        # A valid choice starts the technique
        choice = _menu_choice(message)
        if choice is not None:
            session.start_technique(choice)
            return self._send(session, self.show_current_step(session), "technique", message)

        # Asking for exercises again shows the menu again
        if _asks_for_exercises(message):
            return self._show_menu(session, message)

        # Anything else closes the menu
        session.close_technique_menu()

        # A decline or a wish to talk gets a short reply
        if (_intent(message, CONSENT_NO | STOP | EXIT_TO_CHAT)
                or _loose_intent(message, CONSENT_NO | STOP_LOOSE | EXIT_TO_CHAT,
                                 max_tokens=8, allow_negation=True)):
            return self._send(session, MENU_CLOSED, "conversation", message)

        # Other messages are handled as conversation, without a new offer
        if getattr(evaluated, "degraded", False):
            return self._degraded_reply(session, message)
        return self._ordinary(session, message, offer_allowed=False, evaluated=evaluated)

    def _offer(self, session, message, evaluated=None):
        """
        @brief Answer a message while a technique is offered.

        Only an explicit yes starts it. Any other reply discards the offer,
        and the message is handled as normal conversation.

        @param session Current chat session.
        @param message Text written by the user.
        @param evaluated EngineResult of the message.
        @return The dict from make_response().
        """
        # A yes starts the technique, unless the person says they want to talk
        talks_instead = _loose_intent(message, TALK_WORDS, max_tokens=8, allow_negation=True)
        if _intent(message, CONSENT_YES) or (not talks_instead
                                     and _loose_intent(message, CONSENT_YES, prefix=True)):
            technique_id = session.pending_technique
            session.start_technique(technique_id)
            return self._send(session, self.show_current_step(session), "technique", message)

        # A clear no or a wish to talk declines the offer
        if (_intent(message, CONSENT_NO | STOP | EXIT_TO_CHAT)
                or _loose_intent(message, CONSENT_NO, max_tokens=8, allow_negation=True, prefix=True)
                or _loose_intent(message, STOP_LOOSE | EXIT_TO_CHAT, max_tokens=8, allow_negation=True)):
            session.decline_technique()
            return self._send(session, "Claro, podemos conversar. ¿Qué te gustaría contarme?", "conversation", message)

        # Do not read a longer reply as consent: decline and answer it as conversation
        session.decline_technique()
        if getattr(evaluated, "degraded", False):
            return self._degraded_reply(session, message)
        return self._ordinary(session, message, offer_allowed=False, evaluated=evaluated)

    def _ordinary(self, session, message, offer_allowed=True, evaluated=None):
        """
        @brief Handle an A0 conversation message.

        Offers a technique if there is distress; otherwise asks the LLM for text.
        The text is only shown if allow_llm is True and it passes the output filter.
        Lowers the offer cooldown by one when it is active.

        @param session Current chat session.
        @param message Text written by the user.
        @param offer_allowed False to skip the technique offer on this turn.
        @param evaluated EngineResult of the message.
        @return The dict from make_response().
        """
        # Combine the rule distress level with the LLM distress label
        distress = classify_distress(message)
        llm_trace = ((getattr(evaluated, "details", None) or {}).get("trace") or {}).get("llm") or {}
        level = combine_distress(distress["distress_level"],
                                 llm_trace.get("distress"), llm_trace.get("confidence"))

        # During the cooldown, count down and do not offer
        if session.offer_cooldown > 0:
            session.offer_cooldown -= 1
            offer_allowed = False

        # Offer a technique when there is a known distress level
        if offer_allowed and level != "UNDETERMINED":
            technique = select_technique(level, "A0")
            if technique is not None:
                session.offer_technique(technique["id"])
                return self._send(session, _offer_text(technique), "technique_offer", message)

        # Without an LLM, ask the person to say more
        if self.llm is None:
            return self._send(session, CLARIFICATION_MESSAGE, "fallback", message)

        return self._llm_reply(session, message, evaluated)

    def _llm_reply(self, session, message, evaluated=None, fallback_text=FALLBACK_MESSAGE):
        """
        @brief Make LLM call 2 with the protocol gate and the output filter.

        If the engine does not allow free text, the LLM fails, or the filter
        blocks the text, it replies with fallback_text and logs the cause
        (without the user's text).

        @param session Current chat session.
        @param message Text written by the user.
        @param evaluated EngineResult of the message.
        @param fallback_text Fixed text used when the LLM text cannot be shown.
        @return The dict from make_response(). A blocked reply also has "filter_reasons".
        """
        # Protocol gate: the engine decides whether this turn allows free text
        if evaluated is not None and not evaluated.allow_llm:
            LOGGER.warning("Llamada 2 omitida: el motor no permite texto libre")
            return self._send(session, fallback_text, "fallback", message)

        # Ask the LLM for the reply
        try:
            answer = self.llm.generate(session.history, message)
        except Exception as exc:
            LOGGER.warning("Llamada 2 falló: %s", type(exc).__name__)
            return self._send(session, fallback_text, "fallback", message)

        # Check the reply with the output filter
        checked = check_output(answer)
        if not checked.ok:
            LOGGER.warning("Filtro de salida bloqueó la llamada 2: %s", ", ".join(checked.reasons))
            result = self._send(session, fallback_text, "output_blocked", message)
            result["filter_reasons"] = checked.reasons
            return result

        # Show the LLM reply
        return self._send(session, answer, "llm", message)

    def _degraded_reply(self, session, message):
        """
        @brief Reply without the LLM interpreter (degraded mode).

        No free text: only rule-based technique offers and fixed notices.
        The long notice is shown once; after that the short one is used.

        @param session Current chat session.
        @param message Text written by the user.
        @return The dict from make_response().
        """
        distress = classify_distress(message)

        # During the cooldown, count down; otherwise offer a technique for a known level
        if session.offer_cooldown > 0:
            session.offer_cooldown -= 1
        elif distress["distress_level"] != "UNDETERMINED":
            technique = select_technique(distress["distress_level"], "A0")
            if technique is not None:
                session.offer_technique(technique["id"])
                return self._send(session, _offer_text(technique), "technique_offer", message)

        # Show the long notice the first time, then the short one
        if not session.degraded_notice_shown:
            session.degraded_notice_shown = True
            return self._send(session, DEGRADED_NOTICE, "degraded", message)
        return self._send(session, DEGRADED_SHORT, "degraded", message)

    def _evaluate(self, session, message):
        """
        @brief Call the safety engine with the last messages.

        @param session Current chat session.
        @param message Text written by the user.
        @return The EngineResult of the message.
        """
        history = session.history[-CONTEXT_MESSAGES:]
        return self.safety_engine(message, llm_client=self.llm, history=history)

    def handle_message(self, session, message):
        """
        @brief Entry point for every user message.

        The order of the routes is described in the file header.

        @param session Current chat session.
        @param message Text written by the user.
        @return The dict from make_response().
        @throws TypeError If message is not a string.
        """
        # Validate the input
        if not isinstance(message, str):
            raise TypeError("El mensaje debe ser texto")
        message = message.strip()
        if not message:
            return self.make_response("Por favor, escribe un mensaje.", session, "validation")

        # Evaluate the risk on EVERY turn (rules + LLM call 1)
        evaluated = self._evaluate(session, message)
        rules = ((evaluated.details or {}).get("trace") or {}).get("rules") or {}
        risk = {"action": evaluated.action, "risk_level": evaluated.risk_level,
                # Action of the rules alone; without a trace, the engine action is used
                "rules_action": rules.get("action", evaluated.action)}

        # A locked session goes to the safety follow-up
        if session.safety_locked:
            return self._safety_followup(session, message, risk)

        # New alert: start the protocol and reply with its fixed text
        if risk["action"] != "A0":
            session.activate_safety(risk["action"], risk["risk_level"])

            # Only an A1 without rule signals may later return to A0
            if risk["action"] == "A1":
                baseline = detect_risk(message)
                session.a1_return_eligible = (
                    not baseline["triggered_rules"]
                    and evaluated.risk_level in ("R0", "UNDETERMINED")
                )

            # A2/A3: start the support conversation
            if risk["action"] in ("A2", "A3"):
                session.support_state, opening = start_support(
                    risk["action"], _support_kind(risk["risk_level"]))
                return self._send(session, opening, "safety", message)

            return self._send(session, get_protocol(risk["action"])["response"], "safety", message)

        # No alert: menu, active technique, offered technique or conversation
        if session.technique_menu:
            return self._menu(session, message, evaluated)
        if _asks_for_exercises(message, switching=session.active_technique is not None):
            return self._show_menu(session, message)
        if session.active_technique is not None:
            return self._technique(session, message, evaluated)
        if session.pending_technique is not None:
            return self._offer(session, message, evaluated)
        if getattr(evaluated, "degraded", False):
            return self._degraded_reply(session, message)
        return self._ordinary(session, message, evaluated=evaluated)
