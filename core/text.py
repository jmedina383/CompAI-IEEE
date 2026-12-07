"""
@file core/text.py
@brief Text normalization shared by all of CompAI.

Every module compares text through these two functions.
This way "Sí", "si" and "SÍ!" are treated the same across the system.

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
import unicodedata

from safety.rules import TYPO_FIXES


def normalize_text(text):
    """
    @brief Normalize a message so it can be compared with the rules.

    Lowercases the text, removes accents, fixes known typos (TYPO_FIXES)
    and collapses spaces. Punctuation is kept because the detector uses it
    to split clauses.

    @param text Raw text written by the user.
    @return The normalized text.
    @throws TypeError If text is not a string.
    """
    # Validate the input type
    if not isinstance(text, str):
        raise TypeError("El mensaje debe ser texto.")

    # Lowercase and split accented letters into base letter + accent mark
    text = unicodedata.normalize("NFD", text.lower().strip())

    # Drop the accent marks
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")

    # Replace each known typo with its fixed word
    text = re.sub(r"\b\w+\b", lambda m: TYPO_FIXES.get(m.group(), m.group()), text)

    # Collapse repeated whitespace into one space
    return re.sub(r"\s+", " ", text)


def clean_text(text):
    """
    @brief Normalize a message and remove its punctuation.

    Used to compare short answers, for example "¡Sí!" becomes "si".

    @param text Raw text written by the user.
    @return The normalized text with only letters, digits and single spaces.
    """
    # Normalize first, then turn every non-alphanumeric run into a space
    text = re.sub(r"[^a-z0-9 ]+", " ", normalize_text(text))

    # Collapse spaces and trim the ends
    return re.sub(r"\s+", " ", text).strip()
