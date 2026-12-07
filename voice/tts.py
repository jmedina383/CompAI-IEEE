"""
@file voice/tts.py
@brief Text-to-speech with Piper (local, ONNX).

Reads replies that the system already decided (filtered LLM text in A0,
or fixed protocol texts). It never creates or changes content.
The text is adapted with speech_text.to_speech_text() before synthesis.
This is the alternative engine to Kokoro (TTS_ENGINE=piper). It offers two
voices, male (default) and female. Each one loads only on first use.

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
import io
import os
import wave
from pathlib import Path
from time import perf_counter

from dotenv import load_dotenv

from voice.errors import VoiceError
from voice.options import FEMALE, MALE, default_voice_from_env
from voice.speech_text import to_speech_text

## Maps each voice to (.env variable, default Piper model). Both have a Mexican accent.
VOICE_OPTIONS = {
    MALE: ("PIPER_VOICE_MALE", "es_MX-ald-medium"),
    FEMALE: ("PIPER_VOICE_FEMALE", "es_MX-claude-high"),
}
VOICE_DIR = "models/piper"  ##< Default folder for the Piper voice files.


def download_hint(path):
    """
    @brief Build the command that downloads a missing voice.

    The model name is the file name without .onnx.

    @param path Expected path of the voice .onnx file.
    @return The download command as text.
    """
    return (
        f"python -m piper.download_voices {Path(path).stem} "
        f"--download-dir {Path(path).parent.as_posix()}"
    )


class PiperSynthesizer:
    """
    @brief Converts text to speech with Piper.

    Settings come from the PIPER_* variables in .env.
    Voices load on their first synthesis, not when the app starts.
    """

    engine = "Piper"  ##< Engine name shown in the technical details.

    def __init__(self, voices=None):
        """
        @brief Read and validate the Piper settings.

        @param voices Optional preloaded voices ({name: voice}), used to inject fakes in tests.
        @throws ValueError If the default voice is invalid or PIPER_LENGTH_SCALE is not positive.
        """
        load_dotenv()

        ## Path of the .onnx model for each voice name.
        self.voice_paths = {
            name: Path(os.getenv(env, f"{VOICE_DIR}/{model}.onnx").strip())
            for name, (env, model) in VOICE_OPTIONS.items()
        }

        ## Voice used when the caller does not pick one.
        self.default_voice = default_voice_from_env()

        ## Speech speed factor. Values above 1 speak slower; a calm pace fits this context.
        self.length_scale = float(os.getenv("PIPER_LENGTH_SCALE", "1.15"))

        ## Seconds the last synthesis took, or None before the first one.
        self.last_latency_seconds: float | None = None

        ## Voices already loaded, by name.
        self._voices = dict(voices or {})

        # Reject a speed factor that is zero or negative
        if self.length_scale <= 0:
            raise ValueError("PIPER_LENGTH_SCALE debe ser positivo")

    def describe(self, voice):
        """
        @brief Build a short label for the "Detalles técnicos" panel.

        For example, "Piper es_MX-ald-medium".

        @param voice Voice name: "masculina" or "femenina".
        @return The engine name followed by the model name.
        """
        return f"{self.engine} {self.voice_paths[voice].stem}"

    def _load_voice(self, name):
        """
        @brief Load a voice model (.onnx and its .onnx.json) only once.

        The loaded voice is stored in the voice cache.

        @param name Voice name: "masculina" or "femenina".
        @return The loaded Piper voice.
        @throws VoiceError If the file is missing (with the download command),
                piper-tts is not installed, or the model fails to load.
        """
        # Load the voice only if it is not cached yet
        if name not in self._voices:
            path = self.voice_paths[name]

            # Stop if the model file does not exist
            if not path.is_file():
                raise VoiceError(
                    f"No se encontró la voz {name} ({path}). Descárgala con: "
                    + download_hint(path)
                )

            # Import Piper only when it is needed
            try:
                from piper import PiperVoice
            except ImportError as exc:
                raise VoiceError(
                    "Falta piper-tts: pip install -r requirements-voice.txt"
                ) from exc

            # Load the model and keep it in the cache
            try:
                self._voices[name] = PiperVoice.load(path)
            except Exception as exc:
                raise VoiceError(f"No se pudo cargar la voz {name}: {exc}") from exc

        return self._voices[name]

    def synthesize(self, text, voice=None):
        """
        @brief Create the WAV audio of a message with the chosen voice.

        Also updates last_latency_seconds with the synthesis time.

        @param text Message to read aloud.
        @param voice "masculina" or "femenina". None uses the default voice.
        @return The WAV audio as bytes, or None if there is no text left to read.
        @throws VoiceError If the voice is unknown, cannot load, or synthesis fails.
        """
        # Pick the voice and check that it exists
        name = (voice or self.default_voice).lower()
        if name not in VOICE_OPTIONS:
            raise VoiceError(f"Voz desconocida: {voice}")

        # Adapt the text for speech; stop if nothing is left to read
        spoken = to_speech_text(text)
        if not spoken:
            return None

        # Load the voice and start the timer
        model = self._load_voice(name)
        started = perf_counter()
        buffer = io.BytesIO()

        # Set the speech speed if this Piper version supports SynthesisConfig
        try:
            from piper.config import SynthesisConfig
            config = SynthesisConfig(length_scale=self.length_scale)
        except ImportError:
            config = None  # Older Piper: use its default speed

        # Write the synthesized audio into the WAV buffer
        try:
            with wave.open(buffer, "wb") as wav_file:
                model.synthesize_wav(spoken, wav_file, syn_config=config)
        except Exception as exc:
            raise VoiceError(f"Falló la síntesis de voz: {exc}") from exc

        ## Seconds the last synthesis took (saved after each synthesis).
        self.last_latency_seconds = perf_counter() - started

        return buffer.getvalue()
