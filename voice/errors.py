"""
@file voice/errors.py
@brief Common error for the voice module.

The interface catches VoiceError and shows a notice.
The text conversation keeps working even if voice fails.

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


class VoiceError(Exception):
    """
    @brief Error raised when transcription or speech synthesis fails.

    The message is meant to be shown to the user.
    """
