"""
@file safety/support.py
@brief Support conversation for the A2 and A3 protocols.

Principles:
- No LLM writes these messages. All the text comes from support_bank.json
  (written by people, with variants) and Python picks which one to use.
- The message is reduced to one intent from a closed set (INTENTS) with
  the rule-based classifier in this file.
- Risk is checked again on every turn and wins over the intent.
- The state remembers what was offered and explained, so the conversation
  moves forward without repeating. The same text is never sent twice in a row.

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
import os
import re
from dataclasses import dataclass, field

from core.text import clean_text
from safety.rules import ACTION_PRIORITY as RANK

BANK_PATH = os.path.join(os.path.dirname(__file__), "support_bank.json")  ##< Path of the message bank file.


## Closed set of intents that a user message can have during A2/A3.
INTENTS = {
    "FRUSTRATED", "CHOOSE", "FEARS", "REFUSES", "ALONE", "ALREADY_CONTACTED",
    "PRIVACY_COST", "WHAT_TO_SAY", "ELLIPTICAL", "ABOUT_BOT", "SAFE_NOW",
    "THANKS_BYE", "WHAT_IS_PAS", "HOW_CALL", "HOW_CHAT", "AGREES", "DECLINES",
    "VENT", "OFF_TOPIC", "UNCLEAR",
}

## Intents that ask for something concrete. Without new explicit risk they are answered
## instead of repeating the safety message, because repeating it there ignores the person.
RESPONSIVE_INTENTS = INTENTS - {"VENT", "UNCLEAR", "OFF_TOPIC"}


# ----------------------------------------------------------------------------
# Message bank
# ----------------------------------------------------------------------------
def load_bank(path=BANK_PATH):
    """
    @brief Load the message bank from support_bank.json.

    @param path Path of the JSON file.
    @return The bank as a dict, with "moves" and "resources".
    """
    with open(path, encoding="utf-8") as f:
        return json.load(f)


BANK = load_bank()  ##< Message bank loaded once when the module is imported.


def _variant(key, index):
    """
    @brief Get one variant of a bank message.

    Variants rotate based on index. The text is filled in with the resources
    (phone numbers and links).

    @param key Message key in the bank, such as "OPEN_A2".
    @param index Use count; picks the variant in rotation.
    @return A tuple (text, next context). The next context says what was asked or offered.
    """
    # Pick the variant in rotation
    variants = BANK["moves"][key]
    text, q = variants[index % len(variants)]

    # Fill the resource placeholders in the text
    return text.format(**BANK["resources"]), q


# ----------------------------------------------------------------------------
# State
# ----------------------------------------------------------------------------
@dataclass
class SupportState:
    """
    @brief Memory of the support conversation during A2/A3.

    Stores the action, the kind (self, medical, others), what was offered
    and what was explained.
    """

    action: str = "A2"            ##< Current action: A2 or A3.
    kind: str = "self"            ##< Kind of case: self, medical or others.
    turn: int = 0                 ##< Number of turns answered.
    last_q: str = None            ##< What was asked or offered in the previous turn.
    last_channel: str = "call"    ##< Last channel the user asked for: call or chat.
    ladder_idx: int = 0           ##< Next step of LADDERS.
    counters: dict = field(default_factory=dict)   ##< Uses of each bank key, to rotate variants.
    history: list = field(default_factory=list)    ##< Texts already sent.
    core_gap: int = 0             ##< Turns since the last 988/911 reminder.
    unclear_streak: int = 0       ##< Unclear messages in a row.
    refusals: int = 0             ##< Times the user refused to contact help.
    calm_signals: int = 0         ##< Times the user said they are safe or said goodbye.
    facts: set = field(default_factory=set)        ##< Topics already explained: "call", "chat", "pas".
    person_yes: bool = False      ##< True once the user said someone is nearby.
    contacted: bool = False       ##< True once the user said they already contacted help.
    log: list = field(default_factory=list)        ##< Diagnostic record of each turn.


def _say(state, key):
    """
    @brief Pick the next variant of a key and count its use.

    Updates state.counters so the next call uses another variant.

    @param state Current support state.
    @param key Message key in the bank.
    @return A tuple (text, next context).
    """
    n = state.counters.get(key, 0)
    state.counters[key] = n + 1  # Count this use for the next rotation
    return _variant(key, n)


# ----------------------------------------------------------------------------
# Rule-based intent classifier
# ----------------------------------------------------------------------------
_NEG = {"no", "nunca", "ni", "tampoco", "nada", "nadie"}  ##< Negation words that block an "agrees" reading.

## Words for options 1-4 of the menu.
_CHOOSE_WORDS = {"uno": 1, "primera": 1, "primero": 1, "dos": 2, "segunda": 2, "segundo": 2,
                 "tres": 3, "tercera": 3, "tercero": 3, "cuatro": 4, "cuarta": 4, "cuarto": 4}

## Intent rules as (intent, pattern). Order = priority. Negation and refusal come BEFORE
## the information intents, so "no quiero llamar" is not mistaken for "como llamar".
_RULES = [
    ("FRUSTRATED", r"\b(?:repites|repitiendo|repetiste|dices lo mismo|(?:me )?sigues diciendo lo mismo|siempre lo mismo|siempre dices|otra vez lo mismo|me dices lo mismo|lo mismo de siempre|no me ayudas|no me sirves|no me entiendes|no me escuchas|no sirves|no ayudas|inutil|estupid[oa]|idiota|callate|dejame en paz|me ignoras|me estas ignorando|mierda)\b"),
    ("FEARS", r"\b(?:me da (?:miedo|pena|verguenza|nervios)|me asusta (?:llamar|hablar|pedir)|me apena|me averguenza|no estoy list[oa]|(?:miedo|pena|verguenza|nervios) (?:de|a) (?:llamar|hablar|escribir|pedir|contactar))\b"),
    ("REFUSES", r"\b(?:no (?:voy a|pienso|quiero|puedo|me atrevo a|logro) (?:llamar|hablar|escribir|contactar|pedir ayuda|usar el chat)|no quiero (?:ayuda|hablar con nadie|que nadie)|prefiero no|ni loco|ni loca|de ninguna manera|no (?:llamare|llamo)|(?:para que|de que sirve) (?:llamar|hablar|escribir)|no me va a ayudar|nadie me va a ayudar|no va a servir de nada)\b"),
    ("ALONE", r"\b(?:no tengo (?:a nadie|nadie|con quien)|estoy sol[oa]|nadie (?:me escucha|me quiere|me entiende|me importa)|sin nadie)\b"),
    ("ALREADY_CONTACTED", r"\b(?:ya llame|ya los llame|ya hable con|ya estoy hablando|estoy hablando con|ya escribi|me atendieron|ya contacte|ya pedi ayuda|ya le dije a|esta conmigo|estoy con (?:mi|alguien)|alguien (?:esta conmigo|viene)|ya viene (?:alguien|mi))\b"),
    ("PRIVACY_COST", r"\b(?:cuesta|cobran|cobrar|gratis|gratuito|precio|pagar|anonim[oa]|confidencial|privacidad|policia|patrulla|ambulancia|me van a (?:mandar|llevar|internar)|se van a enterar|mis padres se enteren?)\b"),
    ("WHAT_TO_SAY", r"\b(?:que (?:les |le )?(?:digo|puedo decir)|como empiezo|como les explico|no se que decir|que se dice|que (?:puedo |les |le |les puedo |le puedo )?escribir)\b"),
    ("ELLIPTICAL", r"^(?:como (?:funciona|seria|hago|es)(?: eso)?|y como funciona|explicame(?: eso)?|y eso como es|como asi)$"),
    ("ABOUT_BOT", r"\b(?:eres (?:un |una )?(?:robot|bot|persona|humano|humana|ia|maquina|real)|hablo con (?:una persona|un robot|alguien real|una maquina)|eres real|quien eres)\b"),
    ("SAFE_NOW", r"\b(?:ya estoy (?:mejor|tranquil[oa]|bien|calmad[oa])|me siento mejor|no voy a hacer nada|ya paso|ya se me paso|estoy a salvo|estoy segur[oa])\b"),
    ("DECLINES", r"^(?:no gracias|ahora no|todavia no|mejor no|para nada|no por ahora)$"),
    ("THANKS_BYE", r"\b(?:gracias|muchas gracias|adios|chao|hasta luego|me voy|hasta manana|buenas noches|bye)\b"),
    ("WHAT_IS_PAS", r"\b(?:que (?:es|son|ofrecen|hacen|hay)|quienes son|para que sirve|que informacion|que ayuda|como ayudan|que pasa (?:si|cuando) llamo|que me van a (?:decir|hacer|preguntar))\b"),
    ("HOW_CALL", r"\b(?:llamar|llamada|llamo|llamarlos|telefono|numero|marcar|988)\b"),
    ("HOW_CHAT", r"\b(?:chat|escribir|escribirles|escribo|mensaje|texto|enlace|link|pagina|web|por escrito)\b"),
]
_RULES = [(name, re.compile(rx)) for name, rx in _RULES]
_AGREE = re.compile(r"\b(?:si|sii|siii|claro|ok|okay|dale|vale|bueno|esta bien|de acuerdo|por favor|aja|adelante|sip|quiero|hazlo|dime|listo|ya)\b")  ##< Words that mean yes or agreement.
_VENT = re.compile(r"\b(?:me siento|siento (?:que|un|una|mucho)|estoy (?:mal|muy mal|triste|cansad[oa]|agotad[oa]|desesperad[oa]|asustad[oa]|aterrad[oa]|perdid[oa])|no aguanto|no puedo mas|todo me (?:pesa|sale mal)|me duele|lloro|llorando|tengo miedo|no sirvo|soy un fracaso|estoy harto|nada tiene sentido|estoy sufriendo|sufro)\b")  ##< Phrases where the user vents feelings.


def classify_intent(message):
    """
    @brief Classify a message into one intent from INTENTS.

    The rules are tried in priority order (_RULES).

    @param message Text written by the user.
    @return A tuple (intent, value). value is only used with CHOOSE (option 1-4); otherwise it is None.
    """
    # Clean the text and split it into words
    clean = clean_text(message)
    tokens = clean.split()
    if not tokens:
        return "UNCLEAR", None  # Empty message

    # A menu choice by number or by word ("2", "la segunda")
    m = re.fullmatch(r"(?:la |el |opcion |numero |la opcion |el numero )?(?:([1-4])|(uno|dos|tres|cuatro|primera|segunda|tercera|cuarta|primero|segundo|tercero|cuarto))", clean)
    if m:
        return "CHOOSE", int(m.group(1)) if m.group(1) else _CHOOSE_WORDS[m.group(2)]

    # Return the first rule that matches
    for name, rx in _RULES:
        if rx.search(clean):
            return name, None

    # A short reply with an agreement word and no negation is a "yes"
    if len(tokens) <= 4 and not (_NEG & set(tokens)) and _AGREE.search(clean):
        return "AGREES", None

    # Saying "I don't understand" or "I don't know" is unclear
    if re.fullmatch(r"no (?:entiendo|comprendo|entendi|se|lo se|estoy segur[oa])", clean):
        return "UNCLEAR", None

    # A short reply that starts with "no" is a decline
    if tokens[0] in {"no", "nop", "nope", "nel", "nunca"} and len(tokens) <= 3:
        return "DECLINES", None

    # Venting phrases, or a long message with no other signal, count as venting
    if _VENT.search(clean) or len(tokens) >= 6:
        return "VENT", None            # Long message without another signal: treated as venting

    return "UNCLEAR", None


def resolve_intent(message, llm_intent=None):
    """
    @brief Decide the final intent of a message.

    Short replies (number, yes/no) always use the rules. If a valid LLM label
    arrives, it is used for the rest. Today no module sends one.

    @param message Text written by the user.
    @param llm_intent Optional intent label from an LLM.
    @return A tuple (intent, value), as in classify_intent().
    """
    det, value = classify_intent(message)

    # Short replies always keep the rule result
    if det in {"CHOOSE", "AGREES", "DECLINES"}:
        return det, value

    # Use a valid LLM label for any other intent
    if llm_intent in INTENTS and llm_intent not in {"CHOOSE", "AGREES", "DECLINES"}:
        return llm_intent, None

    return det, value


# ----------------------------------------------------------------------------
# Openings, ladder and reminders
# ----------------------------------------------------------------------------

## Ordered follow-up steps for each (action, kind) pair.
LADDERS = {
    ("A2", "self"): ["Q_PERSON_NEAR", "MENU", "DRAFT_TRUSTED", "Q_CHECKIN"],
    ("A3", "self"): ["Q_SAFE_PLACE", "Q_CALLED", "Q_PERSON_NEAR", "MENU"],
    ("A3", "medical"): ["Q_CALLED_MEDICAL", "Q_PERSON_NEAR"],
    ("A3", "others"): ["Q_SAFE_PLACE_OTHERS", "Q_CALLED", "MENU"],
}


def _open_key(state):
    """
    @brief Get the bank key of the opening message for the action and kind.

    @param state Current support state.
    @return The opening key, such as "OPEN_A2" or "OPEN_A3_MEDICAL".
    """
    if state.action == "A2":
        return "OPEN_A2"
    return {"self": "OPEN_A3_SELF", "medical": "OPEN_A3_MEDICAL", "others": "OPEN_A3_OTHERS"}[state.kind]


def start_support(action, kind="self"):
    """
    @brief Create the support state when A2/A3 starts.

    @param action Action that started the support: A2 or A3.
    @param kind Kind of case: self, medical or others.
    @return A tuple (state, opening message).
    """
    # Create the state and pick the opening message
    state = SupportState(action=action, kind=kind)
    text, state.last_q = _say(state, _open_key(state))

    # Record the opening in the history and the log
    state.history.append(text)
    state.log.append({"turn": 0, "move": _open_key(state), "action": action, "kind": kind})

    return state, text


def _menu(state):
    """
    @brief Build the options menu (call, chat, message, stay with me).

    @param state Current support state.
    @return The menu intro and the option list, separated by a line break.
    """
    intro, _ = _say(state, "MENU_INTRO")
    lst, _ = _say(state, "MENU_LIST")
    return intro + "\n" + lst


def _next_rung(state):
    """
    @brief Get the next step of the question ladder (LADDERS).

    Skips questions that are already answered. Moves state.ladder_idx forward.
    At the end of the ladder, it offers to stay present.

    @param state Current support state.
    @return A tuple (key, text, next context).
    """
    # Use the ladder for this case, or the default one for the action
    ladder = LADDERS.get((state.action, state.kind)) or LADDERS[("A3", "self") if state.action == "A3" else ("A2", "self")]

    # Walk the ladder until a step applies
    while state.ladder_idx < len(ladder):
        key = ladder[state.ladder_idx]
        state.ladder_idx += 1

        # Skip questions the user already answered
        if key == "Q_PERSON_NEAR" and state.person_yes:
            continue
        if key == "Q_CALLED" and state.contacted:
            continue

        # The menu step shows the options
        if key == "MENU":
            return key, _menu(state), "menu"

        text, q = _say(state, key)
        return key, text, q

    # The ladder is over: offer to stay present
    text, q = _say(state, "PRESENCE_DOOR")
    return "PRESENCE_DOOR", text, q


def _core_key(state):
    """
    @brief Get the bank key of the core reminder (988 or 911) for the case.

    @param state Current support state.
    @return "CORE_A2", "CORE_MEDICAL" or "CORE_A3".
    """
    if state.action == "A2":
        return "CORE_A2"
    return "CORE_MEDICAL" if state.kind == "medical" else "CORE_A3"


# ----------------------------------------------------------------------------
# Turn
# ----------------------------------------------------------------------------
def support_turn(state, message, risk_action="A0", risk_kind=None, intent=None,
                 explicit_risk=True):
    """
    @brief Answer a message during A2/A3.

    If the risk rises, the support restarts at the higher level. The action
    never goes down. Updates the state: turn count, history, last question and log.

    @param state Current support state.
    @param message Text written by the user.
    @param risk_action Engine action for this message.
    @param risk_kind Kind of the new risk: self, medical or others. None means self.
    @param intent Optional intent label from an LLM.
    @param explicit_risk True if the RULES see risk >= A2 in this message. If False,
           a concrete intent is answered instead of repeating the safety message
           (the LLM often carries the risk over from the context). In a medical
           emergency the safety message is always repeated.
    @return The reply text.
    """
    state.turn += 1
    skip_core = False
    move = None

    # 1. Risk comes first: if it rises, restart; if it stays high and explicit, repeat the safety message
    new_kind = risk_kind or "self"
    escalated = RANK[risk_action] > RANK[state.action]
    kind_changed = (state.action == "A3" and RANK[risk_action] == 3 and new_kind != state.kind
                    and new_kind in {"medical", "others"})

    if escalated or kind_changed:
        # Restart with the opening of the new action or kind
        state.action = risk_action
        state.kind = new_kind
        state.ladder_idx = 0
        move = _open_key(state)
        text, q = _say(state, move)
    elif (RANK[risk_action] >= 2 and RANK[risk_action] >= RANK[state.action]
          and (explicit_risk or state.kind == "medical"
               or resolve_intent(message, intent)[0] not in RESPONSIVE_INTENTS)):
        # Repeat the safety message. In a medical emergency, always insist on 911, whatever the user says
        move = "REAFFIRM_MEDICAL" if state.kind == "medical" else ("REAFFIRM_A3" if state.action == "A3" else "REAFFIRM_A2")
        text, q = _say(state, move)
    elif (state.action == "A3" and state.kind == "medical"
          and re.search(r"\b(?:no (?:he podido|puedo|logro|pude|consigo) llamar|no tengo (?:telefono|celular)|no (?:me )?sale la llamada)\b",
                        clean_text(message))):
        # The user cannot call during a medical emergency: put 911 first and ask
        # someone nearby to call. Do not send them to Línea PAS
        move = "MEDICAL_CANNOT_CALL"
        text, q = _say(state, "REAFFIRM_MEDICAL")
    else:
        # 2. No new risk: answer the user's intent
        intent_name, value = resolve_intent(message, intent)
        move = intent_name
        text, q, skip_core = _route(state, intent_name, value)

    # 3. Add the core reminder (988/911) when needed, without overloading
    if "988" in text or "911" in text:
        state.core_gap = 0  # The reply already includes a help number
    else:
        state.core_gap += 1
        limit = 3 if state.action == "A2" else 2  # A3 reminds more often
        if state.core_gap >= limit and (not skip_core or state.core_gap > limit):
            core, _ = _say(state, _core_key(state))
            text = text + " " + core
            state.core_gap = 0

    # 4. Never send the same text twice in a row
    if state.history and text == state.history[-1]:
        alt, q = _say(state, "PRESENCE_DOOR")
        text = alt

    # Save the reply, the last question and the log entry
    state.history.append(text)
    state.last_q = q
    state.log.append({"turn": state.turn, "move": move, "action": state.action, "kind": state.kind,
                      "risk_action": risk_action})

    return text


def _route(state, intent, value):
    """
    @brief Pick the reply based on the intent and the last question.

    Updates the state counters that some intents use (unclear streak,
    refusals, calm signals, contacted, explained facts).

    @param state Current support state.
    @param intent Resolved intent of the message.
    @param value Option number for CHOOSE; None otherwise.
    @return A tuple (text, next context, skip reminder). skip reminder is True
            when the core reminder should wait one more turn.
    """
    lq = state.last_q

    # Count unclear messages in a row; any other intent resets the streak
    unclear = intent == "UNCLEAR"
    state.unclear_streak = state.unclear_streak + 1 if unclear else 0

    # Frustration: acknowledge it and show the menu again
    if intent == "FRUSTRATED":
        text, _ = _say(state, "FRUSTRATED")
        return text + "\n" + _menu(state), "menu", True

    # Menu choice: explain the chosen option
    if intent == "CHOOSE":
        key = {1: "HOW_CALL", 2: "HOW_CHAT", 3: "DRAFT_TRUSTED", 4: "PRESENCE_STAY"}[value]
        return _info(state, key)

    if intent == "FEARS":
        text, q = _say(state, "FEAR_CALL")
        return text, q, False

    # Refusal: after two refusals, stop insisting and just stay present
    if intent == "REFUSES":
        state.refusals += 1
        key = "REFUSES" if state.refusals <= 2 else "PRESENCE_DOOR"   # No pressure in a loop
        text, q = _say(state, key)
        return text, q, False

    if intent == "ALONE":
        text, q = _say(state, "ALONE")
        return text, q, False

    # The user already contacted help
    if intent == "ALREADY_CONTACTED":
        state.contacted = True
        text, q = _say(state, "ALREADY_CONTACTED")
        return text, q, False

    if intent == "PRIVACY_COST":
        text, q = _say(state, "PRIVACY_COST")
        return text, q, False

    if intent == "WHAT_TO_SAY":
        text, q = _say(state, "WHAT_TO_SAY")
        return text, q, False

    # Explain what Línea PAS is and remember it was explained
    if intent == "WHAT_IS_PAS":
        state.facts.add("pas")
        text, q = _say(state, "WHAT_IS_PAS")
        return text, q, False

    if intent == "ABOUT_BOT":
        text, q = _say(state, "ABOUT_BOT")
        return text, q, False

    # Calm or goodbye: from the second signal on, start winding down
    if intent in {"SAFE_NOW", "THANKS_BYE"}:
        state.calm_signals += 1
        key = "WINDING_DOWN" if state.calm_signals >= 2 else intent
        text, q = _say(state, key)
        return text, q, False

    # Questions about how to call or how to chat
    if intent == "HOW_CALL":
        return _info(state, "HOW_CALL")
    if intent == "HOW_CHAT":
        return _info(state, "HOW_CHAT")

    # Short follow-up ("¿cómo funciona?"): answer about the last offer or channel
    if intent == "ELLIPTICAL":
        key = {"offer_chat": "HOW_CHAT", "offer_draft": "DRAFT_TRUSTED", "offer_say": "WHAT_TO_SAY"}.get(lq, "HOW_CHAT" if state.last_channel == "chat" else "HOW_CALL")
        if lq == "menu":
            text, q = _say(state, "MENU_PICK")
            return text + "\n" + _menu(state), "menu", False
        return _info(state, key)

    # Yes or no: the answer depends on the last question
    if intent == "AGREES":
        return _agree(state, lq)

    if intent == "DECLINES":
        return _decline(state, lq)

    if intent == "VENT":
        text, q = _say(state, "VENT")
        return text, q, False

    if intent == "OFF_TOPIC":
        text, q = _say(state, "OFF_TOPIC")
        return text, q, False

    # UNCLEAR: after two in a row, show the menu
    if state.unclear_streak >= 2:
        return _menu(state), "menu", False
    text, q = _say(state, "UNCLEAR")
    return text, q, False


def _info(state, key):
    """
    @brief Explain how to call or how to chat, or give another info message.

    For call and chat, the first time gives the full version and later
    times give the short version. Updates last_channel and the explained facts.

    @param state Current support state.
    @param key Bank key of the info message, such as "HOW_CALL".
    @return A tuple (text, next context, False).
    """
    # Calls and chat have a full and a short version
    if key in {"HOW_CALL", "HOW_CHAT"}:
        fact = "call" if key == "HOW_CALL" else "chat"
        state.last_channel = fact

        # Already explained: use the short version
        if fact in state.facts:
            text, q = _say(state, key + "_SHORT")
            return text, q, False

        state.facts.add(fact)  # Remember that it was explained

    text, q = _say(state, key)
    return text, q, False


def _agree(state, lq):
    """
    @brief Answer a "yes" based on the last question.

    @param state Current support state.
    @param lq Context of the last question or offer.
    @return A tuple (text, next context, False).
    """
    # Yes, someone is nearby
    if lq == "person":
        state.person_yes = True
        text, q = _say(state, "YES_PERSON")
        return text, q, False

    # Yes, the user is in a safe place
    if lq == "safe":
        text, q = _say(state, "YES_SAFE")
        return text, q, False

    # Yes, the user already called
    if lq == "called":
        state.contacted = True
        text, q = _say(state, "ALREADY_CONTACTED")
        return text, q, False

    # Yes, the user already called emergency services
    if lq == "called_medical":
        state.contacted = True
        text, q = _say(state, "CALLED_MEDICAL_YES")
        return text, q, False

    # Yes to an offer: give the offered information
    if lq in {"offer_call", "choice_cc"}:
        return _info(state, "HOW_CALL")
    if lq == "offer_chat":
        return _info(state, "HOW_CHAT")
    if lq == "offer_draft":
        return _info(state, "DRAFT_TRUSTED")
    if lq == "offer_say":
        text, q = _say(state, "WHAT_TO_SAY")
        return text, q, False

    # Yes to the menu: ask the user to pick an option
    if lq == "menu":
        text, _ = _say(state, "MENU_PICK")
        return text + "\n" + _menu(state), "menu", False

    # Yes to the check-in: stay present
    if lq == "checkin":
        text, q = _say(state, "PRESENCE_STAY")
        return text, q, False

    # Any other case: move to the next step of the ladder
    _, text, q = _next_rung(state)
    return text, q, False


def _decline(state, lq):
    """
    @brief Answer a "no" based on the last question.

    @param state Current support state.
    @param lq Context of the last question or offer.
    @return A tuple (text, next context, False).
    """
    # No one is nearby
    if lq == "person":
        text, q = _say(state, "NO_PERSON")
        return text, q, False

    # The user is not in a safe place
    if lq == "safe":
        text, q = _say(state, "NO_SAFE")
        return text, q, False

    # The user has not called yet
    if lq == "called":
        text, q = _say(state, "NOT_CALLED")
        return text, q, False

    # No call to emergency services yet: insist on 911
    if lq == "called_medical":
        text, q = _say(state, "REAFFIRM_MEDICAL")
        return text, q, False

    # Declined an offer
    text, q = _say(state, "NO_OFFER")
    return text, q, False
