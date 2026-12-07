"""
@file conversation/vocabulary.py
@brief Vocabulary of short user replies.

The lists are compared with normalized text (core.text). There are two
families on purpose, because they answer different questions:
- Consent and exercise control: "dale" or "perfecto" mean yes.
- A1 questionnaire ("¿has deseado morir?"): "perfecto" is NOT a yes,
  "a veces" IS a yes, and "no estoy seguro" is a valid answer.

The A2/A3 support has its own classifier in safety.support.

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
from core.text import clean_text

# --- Consent and exercise control (ConversationManager) ---

## Replies that accept an offered technique.
CONSENT_YES = {"si", "claro", "dale", "ok", "okay", "vale", "vamos", "quiero intentarlo",
               "me gustaria", "de acuerdo", "hagamoslo", "empecemos", "perfecto"}

## Replies that decline an offered technique.
CONSENT_NO = {"no", "no gracias", "prefiero hablar", "solo hablar", "mejor hablemos",
              "no quiero", "ahora no"}

## Replies that stop an active exercise.
STOP = {"detener", "parar", "cancelar", "terminar", "basta", "no quiero continuar",
        "me incomoda", "me siento peor", "prefiero parar", "no quiero seguir", "quiero parar"}

STOP_LOOSE = STOP - {"terminar"}  ##< Stop words searched inside longer phrases; "terminar" is too common for that.
NEXT = {"siguiente", "continuar", "listo", "hecho", "ya", "proximo", "avanzar", "ok"}  ##< Replies that ask for the next step.
REPEAT = {"repetir", "repitelo", "otra vez", "no entendi", "explicame"}  ##< Replies that ask to repeat the step.
EXIT_TO_CHAT = {"prefiero hablar", "quiero hablar", "hablemos", "cambiemos de tema"}  ##< Replies that leave the exercise to talk.
TALK_WORDS = {"hablar", "hablemos", "conversar", "tema"}  ##< Words that show the person wants to talk.
NEGATION_TOKENS = {"no", "nunca", "tampoco", "ni", "nada"}  ##< Negation words used to read consent.

# --- A1 questionnaire ---

ANSWER_YES = {"si", "claro", "yes", "sip", "aja", "afirmativo", "correcto", "asi es"}  ##< Clear yes answers.

## Answers that say it happens sometimes; they count as yes.
ANSWER_SOMETIMES = {"a veces", "si a veces", "algunas veces", "de vez en cuando", "a ratos",
                    "ultimamente si", "un poco"}

## Clear no answers.
ANSWER_NO = {"no", "nunca", "para nada", "no para nada", "no nunca", "nop", "nope",
             "negativo", "en absoluto", "claro que no"}

## Answers that say the person is not sure.
ANSWER_UNSURE = {"no estoy seguro", "no estoy segura", "no se", "no lo se", "no se si",
                 "tal vez", "quizas", "quiza", "puede ser", "mas o menos", "no estoy seguro de eso"}


def parse_yes_no(text):
    """
    @brief Read an answer to the A1 questionnaire.

    "a veces" counts as "yes" because it says that it happens.

    @param text Answer written by the user.
    @return "yes", "no", "unsure", or None if the answer was not understood.
    """
    # Compare the cleaned text with each answer list
    value = clean_text(text)
    if value in ANSWER_YES or value in ANSWER_SOMETIMES:
        return "yes"
    if value in ANSWER_NO:
        return "no"
    if value in ANSWER_UNSURE:
        return "unsure"

    return None  # The answer does not match any list
