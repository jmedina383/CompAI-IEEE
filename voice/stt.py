"""
@file voice/stt.py
@brief Speech-to-text with faster-whisper.

Whisper runs locally, so the audio never leaves the computer.
Transcription is only an input adapter. The resulting text goes through
the same ConversationManager.handle_message as a typed message, so the
safety engine does not change.
Measures against known Whisper errors:
- A VAD filter so silence is not transcribed.
- Phrases that Whisper invents from empty audio ("Amara.org", ...) are dropped.
- A low-confidence flag asks the user to review the text.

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
from dataclasses import dataclass
from time import perf_counter

from dotenv import load_dotenv

from core.text import clean_text
from voice.errors import VoiceError

SAMPLE_RATE = 16000  ##< Sample rate (Hz) that Whisper expects.

LOW_CONFIDENCE_LOGPROB = -1.0  ##< An average avg_logprob below this value counts as low confidence.

## Phrases Whisper produces from silence or noise (compared after clean_text).
HALLUCINATIONS = (
    "subtitulos realizados por la comunidad de amara org",
    "subtitulos por la comunidad de amara org",
    "subtitulado por la comunidad de amara org",
    "gracias por ver el video",
    "gracias por ver",
    "suscribete",
    "suscribete al canal",
    "no olvides suscribirte",
    "musica",
)


@dataclass(frozen=True)
class Transcription:
    """
    @brief Result of transcribing one recording.

    An empty text means nothing useful was understood.
    """

    text: str                   ##< Transcribed text, without invented phrases.
    duration_seconds: float     ##< Length of the recording in seconds.
    latency_seconds: float      ##< Seconds the transcription took.
    low_confidence: bool        ##< True when the user should review the text.


def is_hallucination(segment_text):
    """
    @brief Check whether a segment is a typical phrase invented by Whisper.

    @param segment_text Text of one Whisper segment.
    @return True if the segment is empty or an invented phrase, False if it should be kept.
    """
    cleaned = clean_text(segment_text)
    return not cleaned or cleaned in HALLUCINATIONS or "amara org" in cleaned


def wav_to_samples(audio_bytes):
    """
    @brief Convert a PCM WAV (8/16/32 bits) into 16 kHz mono float32 samples.

    st.audio_input already records at 16 kHz. Otherwise the audio is
    resampled with linear interpolation. PyAV is not used because
    decode_audio in faster-whisper 1.2 fails with av>=15.

    @param audio_bytes Content of the WAV file.
    @return A numpy float32 array with values between -1 and 1.
    @throws VoiceError If the audio is not a valid WAV or its sample width is not supported.
    """
    import numpy as np

    # Read the WAV header and raw frames
    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wav:
            rate, width = wav.getframerate(), wav.getsampwidth()
            channels = wav.getnchannels()
            frames = wav.readframes(wav.getnframes())
    except (wave.Error, EOFError) as exc:
        raise VoiceError("El audio grabado no es un WAV válido.") from exc

    # Convert the frames to floats based on the bytes per sample
    if width == 1:
        samples = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128) / 128.0  # 8-bit is unsigned
    elif width == 2:
        samples = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 4:
        samples = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise VoiceError("Formato de audio no soportado.")

    # Mix several channels into one by averaging them
    if channels > 1:
        samples = samples[: len(samples) - len(samples) % channels]  # Drop an incomplete last frame
        samples = samples.reshape(-1, channels).mean(axis=1)

    # Resample to 16 kHz when the recording uses another rate
    if rate != SAMPLE_RATE and len(samples):
        target = int(len(samples) * SAMPLE_RATE / rate)
        positions = np.linspace(0, len(samples) - 1, target)
        samples = np.interp(positions, np.arange(len(samples)), samples)

    return samples.astype(np.float32)


class WhisperTranscriber:
    """
    @brief Converts speech to text with faster-whisper.

    Settings come from the WHISPER_* variables in .env.
    The model loads on the first transcription, not when the app starts.
    """

    def __init__(self, model=None):
        """
        @brief Read and validate the Whisper settings.

        @param model Optional preloaded model, used to inject a fake in tests.
        @throws ValueError If WHISPER_MODEL is empty or WHISPER_MAX_SECONDS is not positive.
        """
        load_dotenv()

        ## Whisper model size, for example "small".
        self.model_size = os.getenv("WHISPER_MODEL", "small").strip()

        ## Device that runs the model, for example "cpu".
        self.device = os.getenv("WHISPER_DEVICE", "cpu").strip()

        ## Numeric precision of the model, for example "int8".
        self.compute_type = os.getenv("WHISPER_COMPUTE_TYPE", "int8").strip()

        ## Spoken language, or None to let Whisper detect it.
        self.language = os.getenv("WHISPER_LANGUAGE", "es").strip() or None

        ## Folder where the model is downloaded, or None for the default cache.
        self.download_root = os.getenv("WHISPER_DOWNLOAD_ROOT", "").strip() or None

        ## Longest recording allowed, in seconds.
        self.max_seconds = float(os.getenv("WHISPER_MAX_SECONDS", "120"))

        ## Loaded Whisper model, or None until the first transcription.
        self._model = model

        # Validate the settings
        if not self.model_size:
            raise ValueError("WHISPER_MODEL no puede estar vacío")
        if self.max_seconds <= 0:
            raise ValueError("WHISPER_MAX_SECONDS debe ser positivo")

    def _load_model(self):
        """
        @brief Load the Whisper model only once.

        The first time, the model is downloaded (needs internet).
        After that it works offline.

        @return The loaded Whisper model.
        @throws VoiceError If faster-whisper is not installed or the model fails to load.
        """
        # Load the model only if it is not loaded yet
        if self._model is None:
            # Import faster-whisper only when it is needed
            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:
                raise VoiceError(
                    "Falta faster-whisper: pip install -r requirements-voice.txt"
                ) from exc

            # Create the model and keep it for later calls
            try:
                self._model = WhisperModel(
                    self.model_size,
                    device=self.device,
                    compute_type=self.compute_type,
                    download_root=self.download_root,
                )
            except Exception as exc:
                raise VoiceError(
                    f"No se pudo cargar el modelo Whisper '{self.model_size}': {exc}"
                ) from exc

        return self._model

    def transcribe(self, audio_bytes):
        """
        @brief Convert a WAV recording into text.

        @param audio_bytes Content of the recorded WAV file.
        @return A Transcription with the text, durations and confidence flag.
        @throws VoiceError If the audio is empty, invalid or too long, or the model fails.
        """
        # Reject an empty recording
        if not audio_bytes:
            raise VoiceError("La grabación está vacía.")

        # Decode the audio and check its length
        samples = wav_to_samples(audio_bytes)
        duration = len(samples) / SAMPLE_RATE
        if duration > self.max_seconds:
            raise VoiceError(
                f"La grabación dura más de {int(self.max_seconds)} segundos; "
                "intenta con un mensaje más corto."
            )

        # Load the model and start the timer
        model = self._load_model()
        started = perf_counter()

        # Run Whisper with the VAD filter on
        try:
            segments, _info = model.transcribe(
                samples,
                language=self.language,
                beam_size=5,
                vad_filter=True,
                condition_on_previous_text=False,
            )
            segments = list(segments)   # The transcription runs while iterating
        except Exception as exc:
            raise VoiceError(f"Falló la transcripción: {exc}") from exc

        # Drop invented phrases and join the remaining segments
        kept = [s for s in segments if not is_hallucination(s.text)]
        text = " ".join(s.text.strip() for s in kept).strip()

        # Flag low confidence when the average log probability is too low
        low_confidence = bool(kept) and (
            sum(s.avg_logprob for s in kept) / len(kept) < LOW_CONFIDENCE_LOGPROB
        )

        # Build the result
        return Transcription(
            text=text,
            duration_seconds=duration,
            latency_seconds=perf_counter() - started,
            low_confidence=low_confidence,
        )
