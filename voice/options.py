"""
@file voice/options.py
@brief Options shared by the text-to-speech engines (Kokoro and Piper).

Holds the voice names, the default voice and the conversion of
audio samples to WAV.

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

MALE = "masculina"  ##< Name of the male voice option.
FEMALE = "femenina"  ##< Name of the female voice option.
VOICE_NAMES = (MALE, FEMALE)  ##< Valid voice names.


def default_voice_from_env():
    """
    @brief Read the default voice from the environment.

    Uses TTS_DEFAULT_VOICE, or PIPER_DEFAULT_VOICE (its older name).
    Falls back to the male voice when neither is set.

    @return The voice name: "masculina" or "femenina".
    @throws ValueError If the value is not a valid voice name.
    """
    # Read the setting, preferring the new name over the old one
    value = (
        os.getenv("TTS_DEFAULT_VOICE") or os.getenv("PIPER_DEFAULT_VOICE") or MALE
    ).strip().lower()

    # Reject any value that is not a known voice
    if value not in VOICE_NAMES:
        raise ValueError("TTS_DEFAULT_VOICE debe ser " + " o ".join(VOICE_NAMES))

    return value


def samples_to_wav(samples, sample_rate):
    """
    @brief Convert float audio samples into a 16-bit PCM WAV file.

    @param samples Float samples between -1 and 1.
    @param sample_rate Number of samples per second.
    @return The WAV file as bytes.
    """
    import numpy as np

    # Clip the samples to [-1, 1] and scale them to 16-bit integers
    pcm = (np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0) * 32767).astype("<i2")

    # Write a mono, 16-bit WAV into an in-memory buffer
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)  # 2 bytes = 16 bits per sample
        wav_file.setframerate(int(sample_rate))
        wav_file.writeframes(pcm.tobytes())

    return buffer.getvalue()
