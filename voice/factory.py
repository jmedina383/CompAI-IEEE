"""
@file voice/factory.py
@brief Factory for the voice components.

Voice is optional. If VOICE_ENABLED=false or the packages from
requirements-voice.txt are missing, the factory returns None and the
interface keeps working with text only.
TTS_ENGINE picks the text-to-speech engine: kokoro (default) or piper.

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
import os
from importlib.util import find_spec

from dotenv import load_dotenv

from voice.kokoro_tts import KokoroSynthesizer
from voice.stt import WhisperTranscriber
from voice.tts import PiperSynthesizer

## Maps each engine name to (package that must be installed, synthesizer class).
TTS_ENGINES = {
    "kokoro": ("kokoro_onnx", KokoroSynthesizer),
    "piper": ("piper", PiperSynthesizer),
}


def voice_enabled():
    """
    @brief Check whether voice is turned on in the settings.

    Reads VOICE_ENABLED from .env. The default is true.

    @return True if voice is enabled, False if it is set to "0", "false" or "no".
    """
    load_dotenv()
    return os.getenv("VOICE_ENABLED", "true").strip().lower() not in ("0", "false", "no")


def create_transcriber():
    """
    @brief Create the speech-to-text transcriber.

    Does not load the model. It only checks that faster-whisper is installed.

    @return A WhisperTranscriber, or None if voice is disabled or unavailable.
    """
    # Stop early when voice is off or faster-whisper is missing
    if not voice_enabled() or find_spec("faster_whisper") is None:
        return None

    return WhisperTranscriber()


def create_synthesizer():
    """
    @brief Create the synthesizer for the engine set in TTS_ENGINE.

    Does not load the model. It only checks that the package exists.

    @return The synthesizer, or None if voice is disabled or its package is missing.
    @throws ValueError If TTS_ENGINE is not kokoro or piper.
    """
    # Stop early when voice is off
    if not voice_enabled():
        return None

    # Read and validate the engine name
    engine = os.getenv("TTS_ENGINE", "kokoro").strip().lower()
    if engine not in TTS_ENGINES:
        raise ValueError("TTS_ENGINE debe ser " + " o ".join(TTS_ENGINES))

    # Return None if the engine's package is not installed
    package, synthesizer = TTS_ENGINES[engine]
    if find_spec(package) is None:
        return None

    return synthesizer()
