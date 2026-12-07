"""
@file voice/speech_text.py
@brief Adapts CompAI text so it can be read aloud.

The text on screen does not change. Only what the user hears is adjusted:
- Phone and help numbers are read digit by digit
  ("988" becomes "nueve ocho ocho", not "novecientos ochenta y ocho").
- Links are replaced with a reference to the screen.
- Formatting symbols and emojis are removed.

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

## Spanish word for each digit, used to read numbers digit by digit.
DIGIT_WORDS = {
    "0": "cero", "1": "uno", "2": "dos", "3": "tres", "4": "cuatro",
    "5": "cinco", "6": "seis", "7": "siete", "8": "ocho", "9": "nueve",
}

SHORT_CODES = ("988", "911")  ##< Short help numbers that are read digit by digit.

LINK_PHRASE = "el enlace que aparece en pantalla"  ##< Phrase spoken in place of a link.

_URL = re.compile(r"(?:https?://|www\.)\S+?(?=[.,;:)]?(?:\s|$))")  ##< Matches a link, without its trailing punctuation.
_PHONE = re.compile(r"\b\d{1,4}(?:-\d{3,4}){2,3}\b")  ##< Matches a phone number with dashes.
_SHORT_CODE = re.compile(r"\b(?:" + "|".join(SHORT_CODES) + r")\b")  ##< Matches a short help number.
_FORMAT = re.compile(r"[*_`#>•]+")  ##< Matches Markdown and bullet symbols.
_EMOJI = re.compile(r"[\U0001F000-\U0001FAFF☀-➿️‍]")  ##< Matches emojis and their joiner characters.


def spell_digits(number):
    """
    @brief Spell a number digit by digit.

    For example, "988" becomes "nueve ocho ocho".

    @param number Text with the digits to spell. Non-digit characters are skipped.
    @return The digit words separated by spaces.
    """
    return " ".join(DIGIT_WORDS[d] for d in number if d in DIGIT_WORDS)


def _spell_phone(match):
    """
    @brief Spell a phone number as digit groups separated by commas.

    For example, "1-800-981-0023" is read group by group.
    The commas make the voice pause briefly between groups.

    @param match Regex match that holds the phone number.
    @return The spoken version of the phone number.
    """
    return ", ".join(spell_digits(group) for group in match.group().split("-"))


def to_speech_text(text):
    """
    @brief Build the version of a message that the voice synthesizer reads.

    @param text Message as shown on screen.
    @return The text to speak, or "" if nothing is left to read.
    @throws TypeError If text is not a string.
    """
    # Validate the input type
    if not isinstance(text, str):
        raise TypeError("El mensaje debe ser texto.")

    # Replace links with a reference to the screen
    spoken = _URL.sub(LINK_PHRASE, text)

    # Spell phone numbers and short help numbers digit by digit
    spoken = _PHONE.sub(_spell_phone, spoken)
    spoken = _SHORT_CODE.sub(lambda m: spell_digits(m.group()), spoken)

    # Remove formatting symbols and emojis
    spoken = _FORMAT.sub("", spoken)
    spoken = _EMOJI.sub("", spoken)
    spoken = spoken.replace("·", ",")  # A middle dot becomes a short pause

    # Collapse spaces and trim the ends
    return re.sub(r"\s+", " ", spoken).strip()
