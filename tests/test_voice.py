"""
    Este archivo implementa las pruebas del módulo de voz con motores simulados:
    adaptación del texto hablado, filtro de alucinaciones de Whisper, lectura de
    WAV, límites de duración, síntesis y degradación cuando la voz no está
    disponible. No necesitan descargar modelos ni tener faster-whisper/piper.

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
import wave
from types import SimpleNamespace

import pytest

from voice import factory
from voice.errors import VoiceError
from voice.speech_text import LINK_PHRASE, to_speech_text
from voice.stt import WhisperTranscriber, is_hallucination, wav_to_samples
from voice import kokoro_tts
from voice.kokoro_tts import KokoroSynthesizer
from voice.options import FEMALE, MALE
from voice.tts import PiperSynthesizer


def make_wav(seconds=1.0, rate=16000, channels=1, amplitude=0):
    """
        make_wav(): WAV PCM de 16 bits con un valor constante (silencio por defecto)
    """
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        frame = amplitude.to_bytes(2, "little", signed=True) * channels
        wav.writeframes(frame * int(seconds * rate))
    return buffer.getvalue()


class FakeWhisper:
    """
        FakeWhisper: modelo simulado que devuelve segmentos fijos
    """

    def __init__(self, segments):
        self.segments = segments
        self.calls = []

    def transcribe(self, samples, **kwargs):
        self.calls.append(kwargs)
        return iter(self.segments), SimpleNamespace(language="es")


def segment(text, avg_logprob=-0.3):
    return SimpleNamespace(text=text, avg_logprob=avg_logprob)


# ------------------------------------------
# Texto hablado
# ------------------------------------------

def test_crisis_numbers_are_read_digit_by_digit():
    spoken = to_speech_text("Llama al 988 o al 1-800-981-0023. Si hay peligro, al 911.")
    assert "nueve ocho ocho" in spoken
    assert "uno, ocho cero cero, nueve ocho uno, cero cero dos tres" in spoken
    assert "nueve uno uno" in spoken
    assert not any(ch.isdigit() for ch in spoken)


def test_links_and_format_are_not_read_aloud():
    spoken = to_speech_text("Escribe en https://lineapas.assmca.pr.gov/. **Estoy aquí** 💙")
    assert "https" not in spoken and "*" not in spoken and "💙" not in spoken
    assert LINK_PHRASE + "." in spoken
    assert "Estoy aquí" in spoken


def test_ordinary_numbers_stay_as_numbers():
    spoken = to_speech_text("Grounding 5-4-3-2-1: inhala 4 segundos.")
    assert "5-4-3-2-1" in spoken and "4 segundos" in spoken


# ------------------------------------------
# Voz a texto
# ------------------------------------------

@pytest.mark.parametrize("text", [
    "Subtítulos realizados por la comunidad de Amara.org",
    "¡Gracias por ver el video!",
    "   ",
])
def test_known_whisper_hallucinations_are_detected(text):
    assert is_hallucination(text)


def test_real_speech_is_not_a_hallucination():
    assert not is_hallucination("Me siento muy ansioso, gracias por escucharme")


def test_wav_is_decoded_to_mono_float_samples():
    samples = wav_to_samples(make_wav(seconds=0.5, channels=2, amplitude=16384))
    assert len(samples) == 8000
    assert abs(float(samples[0]) - 0.5) < 1e-6


def test_other_sample_rates_are_resampled_to_16k():
    samples = wav_to_samples(make_wav(seconds=1.0, rate=48000, amplitude=8192))
    assert len(samples) == 16000
    assert abs(float(samples[100]) - 0.25) < 1e-6


def test_invalid_audio_raises_voice_error():
    with pytest.raises(VoiceError):
        wav_to_samples(b"no es audio")


def test_transcription_joins_segments_and_drops_hallucinations():
    model = FakeWhisper([
        segment(" Hoy tuve un ataque de pánico."),
        segment(" Subtítulos realizados por la comunidad de Amara.org"),
    ])
    result = WhisperTranscriber(model=model).transcribe(make_wav())
    assert result.text == "Hoy tuve un ataque de pánico."
    assert not result.low_confidence
    assert model.calls[0]["language"] == "es" and model.calls[0]["vad_filter"] is True


def test_only_hallucinations_gives_empty_text():
    model = FakeWhisper([segment("Gracias por ver el video.")])
    assert WhisperTranscriber(model=model).transcribe(make_wav()).text == ""


def test_low_confidence_is_flagged():
    model = FakeWhisper([segment("me quiero ir", avg_logprob=-1.6)])
    assert WhisperTranscriber(model=model).transcribe(make_wav()).low_confidence


def test_long_recordings_are_rejected(monkeypatch):
    monkeypatch.setenv("WHISPER_MAX_SECONDS", "2")
    model = FakeWhisper([segment("hola")])
    with pytest.raises(VoiceError, match="más de 2 segundos"):
        WhisperTranscriber(model=model).transcribe(make_wav(seconds=3))
    assert model.calls == []


def test_empty_recording_is_rejected():
    with pytest.raises(VoiceError):
        WhisperTranscriber(model=FakeWhisper([])).transcribe(b"")


def test_model_errors_become_voice_errors():
    class Broken:
        def transcribe(self, samples, **kwargs):
            raise RuntimeError("sin memoria")

    with pytest.raises(VoiceError, match="sin memoria"):
        WhisperTranscriber(model=Broken()).transcribe(make_wav())


# ------------------------------------------
# Texto a voz
# ------------------------------------------

class FakeVoice:
    """
        FakeVoice: voz simulada; guarda el texto recibido y escribe 0.1 s de audio
    """

    def __init__(self):
        self.texts = []

    def synthesize_wav(self, text, wav_file, syn_config=None):
        self.texts.append(text)
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(22050)
        wav_file.writeframes(b"\x00\x00" * 2205)


def two_voices(monkeypatch):
    """
        two_voices(): sintetizador con las dos voces simuladas; la masculina por defecto
    """
    monkeypatch.setenv("TTS_DEFAULT_VOICE", MALE)
    voices = {MALE: FakeVoice(), FEMALE: FakeVoice()}
    return PiperSynthesizer(voices=voices), voices


def test_synthesis_returns_wav_of_the_spoken_text(monkeypatch):
    tts, voices = two_voices(monkeypatch)
    audio = tts.synthesize("Llama al 988.")
    assert audio[:4] == b"RIFF"
    assert voices[MALE].texts == ["Llama al nueve ocho ocho."]


def test_male_voice_is_the_default(monkeypatch):
    tts, voices = two_voices(monkeypatch)
    tts.synthesize("Hola")
    assert voices[MALE].texts and not voices[FEMALE].texts


def test_female_voice_can_be_chosen(monkeypatch):
    tts, voices = two_voices(monkeypatch)
    tts.synthesize("Hola", FEMALE)
    assert voices[FEMALE].texts == ["Hola"] and not voices[MALE].texts


def test_default_voice_comes_from_env(monkeypatch):
    monkeypatch.setenv("TTS_DEFAULT_VOICE", "Femenina")
    assert PiperSynthesizer().default_voice == FEMALE
    monkeypatch.setenv("TTS_DEFAULT_VOICE", "robot")
    with pytest.raises(ValueError):
        PiperSynthesizer()


def test_old_piper_default_voice_variable_still_works(monkeypatch):
    monkeypatch.setenv("TTS_DEFAULT_VOICE", "")
    monkeypatch.setenv("PIPER_DEFAULT_VOICE", FEMALE)
    assert KokoroSynthesizer().default_voice == FEMALE


def test_unknown_voice_is_rejected(monkeypatch):
    tts, _ = two_voices(monkeypatch)
    with pytest.raises(VoiceError, match="desconocida"):
        tts.synthesize("Hola", "robot")


def test_nothing_to_read_returns_none(monkeypatch):
    tts, voices = two_voices(monkeypatch)
    assert tts.synthesize("💙") is None
    assert voices[MALE].texts == []


def test_missing_voice_file_explains_how_to_download(monkeypatch, tmp_path):
    monkeypatch.setenv("PIPER_VOICE_FEMALE", str(tmp_path / "es_MX-claude-high.onnx"))
    with pytest.raises(VoiceError, match="download_voices es_MX-claude-high"):
        PiperSynthesizer().synthesize("Hola", FEMALE)


# ------------------------------------------
# Kokoro (motor por defecto)
# ------------------------------------------

class FakeKokoro:
    """
        FakeKokoro: modelo simulado; guarda cada llamada y devuelve 0.1 s de silencio
    """

    def __init__(self):
        self.calls = []

    def create(self, text, voice, speed=1.0, lang="en-us"):
        import numpy as np
        self.calls.append({"text": text, "voice": voice, "speed": speed, "lang": lang})
        return np.zeros(2400, dtype=np.float32), 24000


@pytest.fixture
def kokoro_defaults(monkeypatch):
    """
        kokoro_defaults(): aísla las pruebas del .env local (usa los valores por defecto)
    """
    monkeypatch.setattr(kokoro_tts, "load_dotenv", lambda: None)
    for name in ("KOKORO_MODEL_PATH", "KOKORO_VOICES_PATH", "KOKORO_VOICE_MALE",
                 "KOKORO_VOICE_FEMALE", "KOKORO_LANG", "KOKORO_SPEED",
                 "TTS_DEFAULT_VOICE", "PIPER_DEFAULT_VOICE"):
        monkeypatch.delenv(name, raising=False)


def test_kokoro_defaults_to_em_alex_with_latin_american_spanish(kokoro_defaults):
    engine = FakeKokoro()
    audio = KokoroSynthesizer(engine=engine).synthesize("Llama al 988.")
    assert audio[:4] == b"RIFF"
    with wave.open(io.BytesIO(audio)) as wav:
        assert wav.getframerate() == 24000 and wav.getnframes() == 2400
    assert engine.calls == [{
        "text": "Llama al nueve ocho ocho.", "voice": "em_alex",
        "speed": 0.95, "lang": "es-419",
    }]


def test_kokoro_female_voice_is_ef_dora(kokoro_defaults):
    engine = FakeKokoro()
    KokoroSynthesizer(engine=engine).synthesize("Hola", FEMALE)
    assert engine.calls[0]["voice"] == "ef_dora"


def test_kokoro_rejects_unknown_voice_and_empty_text(kokoro_defaults):
    engine = FakeKokoro()
    tts = KokoroSynthesizer(engine=engine)
    with pytest.raises(VoiceError, match="desconocida"):
        tts.synthesize("Hola", "robot")
    assert tts.synthesize("💙") is None
    assert engine.calls == []


def test_kokoro_missing_model_explains_how_to_download(kokoro_defaults, monkeypatch, tmp_path):
    monkeypatch.setenv("KOKORO_MODEL_PATH", str(tmp_path / "kokoro-v1.0.onnx"))
    with pytest.raises(VoiceError, match="curl.exe"):
        KokoroSynthesizer().synthesize("Hola")


def test_kokoro_errors_become_voice_errors(kokoro_defaults):
    class Broken:
        def create(self, *args, **kwargs):
            raise RuntimeError("fonemas inválidos")

    with pytest.raises(VoiceError, match="fonemas"):
        KokoroSynthesizer(engine=Broken()).synthesize("Hola")


def test_kokoro_invalid_speed_raises_value_error(kokoro_defaults, monkeypatch):
    monkeypatch.setenv("KOKORO_SPEED", "5")
    with pytest.raises(ValueError):
        KokoroSynthesizer()


# ------------------------------------------
# Fábrica y degradación
# ------------------------------------------

@pytest.mark.parametrize("engine, expected", [
    ("kokoro", KokoroSynthesizer), ("Piper", PiperSynthesizer),
])
def test_factory_builds_the_configured_engine(monkeypatch, engine, expected):
    monkeypatch.setenv("VOICE_ENABLED", "true")
    monkeypatch.setenv("TTS_ENGINE", engine)
    monkeypatch.setattr(factory, "find_spec", lambda name: object())
    assert isinstance(factory.create_synthesizer(), expected)


def test_factory_rejects_unknown_engine(monkeypatch):
    monkeypatch.setenv("VOICE_ENABLED", "true")
    monkeypatch.setenv("TTS_ENGINE", "robot")
    with pytest.raises(ValueError):
        factory.create_synthesizer()


def test_voice_can_be_disabled_from_env(monkeypatch):
    monkeypatch.setenv("VOICE_ENABLED", "false")
    assert factory.create_transcriber() is None
    assert factory.create_synthesizer() is None


def test_missing_dependencies_disable_voice(monkeypatch):
    monkeypatch.setenv("VOICE_ENABLED", "true")
    monkeypatch.setattr(factory, "find_spec", lambda name: None)
    assert factory.create_transcriber() is None
    assert factory.create_synthesizer() is None


def test_invalid_config_raises_value_error(monkeypatch):
    monkeypatch.setenv("PIPER_LENGTH_SCALE", "0")
    with pytest.raises(ValueError):
        PiperSynthesizer()
