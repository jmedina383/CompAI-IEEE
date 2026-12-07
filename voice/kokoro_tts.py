"""
@file voice/kokoro_tts.py
@brief Text-to-speech with Kokoro (kokoro-onnx).

This is the default engine. It runs on the CPU with onnxruntime, so the
GPU stays free for Ollama, and it behaves the same on any computer.
Voices: em_alex (male, default) and ef_dora (female).
Phonemes use "es-419" (Latin American Spanish). With "es", Kokoro would
pronounce c/z as in Spain ("graθias").
Like Piper, it only reads replies that the system already decided.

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
from pathlib import Path
from time import perf_counter

from dotenv import load_dotenv

from voice.errors import VoiceError
from voice.options import FEMALE, MALE, VOICE_NAMES, default_voice_from_env, samples_to_wav
from voice.speech_text import to_speech_text

MODEL_DIR = "models/kokoro"  ##< Default folder for the Kokoro files.
RELEASE_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"  ##< Where the model files are downloaded from.

## Commands shown to the user when the Kokoro files are missing.
DOWNLOAD_HINT = (
    f"mkdir {MODEL_DIR}; "
    f"curl.exe -L -o {MODEL_DIR}/kokoro-v1.0.onnx {RELEASE_URL}/kokoro-v1.0.onnx; "
    f"curl.exe -L -o {MODEL_DIR}/voices-v1.0.bin {RELEASE_URL}/voices-v1.0.bin"
)


class KokoroSynthesizer:
    """
    @brief Converts text to speech with Kokoro.

    Settings come from the KOKORO_* variables in .env.
    The model loads on the first synthesis, not when the app starts.
    """

    engine = "Kokoro"  ##< Engine name shown in the technical details.

    def __init__(self, engine=None):
        """
        @brief Read and validate the Kokoro settings.

        @param engine Optional preloaded model, used to inject a fake in tests.
        @throws ValueError If the default voice is invalid or KOKORO_SPEED is not between 0.5 and 2.0.
        """
        load_dotenv()

        ## Path of the Kokoro .onnx model.
        self.model_path = Path(
            os.getenv("KOKORO_MODEL_PATH", f"{MODEL_DIR}/kokoro-v1.0.onnx").strip()
        )

        ## Path of the voices .bin file.
        self.voices_path = Path(
            os.getenv("KOKORO_VOICES_PATH", f"{MODEL_DIR}/voices-v1.0.bin").strip()
        )

        ## Kokoro voice id for each voice name.
        self.voice_ids = {
            MALE: os.getenv("KOKORO_VOICE_MALE", "em_alex").strip(),
            FEMALE: os.getenv("KOKORO_VOICE_FEMALE", "ef_dora").strip(),
        }

        ## Language code used for phonemes.
        self.lang = os.getenv("KOKORO_LANG", "es-419").strip()

        ## Speech speed. Values below 1 speak slower.
        self.speed = float(os.getenv("KOKORO_SPEED", "0.95"))

        ## Voice used when the caller does not pick one.
        self.default_voice = default_voice_from_env()

        ## Seconds the last synthesis took, or None before the first one.
        self.last_latency_seconds: float | None = None

        ## Loaded Kokoro model, or None until the first synthesis.
        self._engine = engine

        # Reject a speed outside the allowed range
        if not 0.5 <= self.speed <= 2.0:
            raise ValueError("KOKORO_SPEED debe estar entre 0.5 y 2.0")

    def describe(self, voice):
        """
        @brief Build a short label for the "Detalles técnicos" panel.

        For example, "Kokoro em_alex (es-419)".

        @param voice Voice name: "masculina" or "femenina".
        @return The engine name, the voice id and the language.
        """
        return f"{self.engine} {self.voice_ids[voice]} ({self.lang})"

    def _load_engine(self):
        """
        @brief Load the model and the voices file only once.

        @return The loaded Kokoro model.
        @throws VoiceError If files are missing (with the download commands),
                kokoro-onnx is not installed, or the model fails to load.
        """
        # Load the model only if it is not loaded yet
        if self._engine is None:
            # Stop if any of the two files is missing
            missing = [str(p) for p in (self.model_path, self.voices_path) if not p.is_file()]
            if missing:
                raise VoiceError(
                    "No se encontró el modelo de Kokoro (" + ", ".join(missing)
                    + "). Descárgalo con: " + DOWNLOAD_HINT
                )

            # Import Kokoro only when it is needed
            try:
                from kokoro_onnx import Kokoro
            except ImportError as exc:
                raise VoiceError(
                    "Falta kokoro-onnx: pip install -r requirements-voice.txt"
                ) from exc

            # Load the model and keep it for later calls
            try:
                self._engine = Kokoro(str(self.model_path), str(self.voices_path))
            except Exception as exc:
                raise VoiceError(f"No se pudo cargar Kokoro: {exc}") from exc

        return self._engine

    def synthesize(self, text, voice=None):
        """
        @brief Create the WAV audio of a message with the chosen voice.

        Also updates last_latency_seconds with the synthesis time.

        @param text Message to read aloud.
        @param voice "masculina" or "femenina". None uses the default voice.
        @return The WAV audio as bytes, or None if there is no text left to read.
        @throws VoiceError If the voice is unknown, the model cannot load, or synthesis fails.
        """
        # Pick the voice and check that it exists
        name = (voice or self.default_voice).lower()
        if name not in VOICE_NAMES:
            raise VoiceError(f"Voz desconocida: {voice}")

        # Adapt the text for speech; stop if nothing is left to read
        spoken = to_speech_text(text)
        if not spoken:
            return None

        # Load the model and start the timer
        engine = self._load_engine()
        started = perf_counter()

        # Generate the audio samples
        try:
            samples, sample_rate = engine.create(
                spoken, voice=self.voice_ids[name], speed=self.speed, lang=self.lang
            )
        except Exception as exc:
            raise VoiceError(f"Falló la síntesis de voz: {exc}") from exc

        ## Seconds the last synthesis took (saved after each synthesis).
        self.last_latency_seconds = perf_counter() - started

        # Convert the samples into WAV bytes
        return samples_to_wav(samples, sample_rate)
