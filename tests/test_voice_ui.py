"""
    Este archivo implementa las pruebas de la voz dentro de la interfaz Streamlit
    con Whisper y Kokoro simulados: un mensaje de voz entra por el mismo motor de
    seguridad que uno escrito, el micrófono no repite transcripciones, el audio
    vacío no crea mensajes y la respuesta puede leerse en voz alta.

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
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from tests.test_voice import FakeKokoro, FakeVoice, FakeWhisper, make_wav, segment
from voice import factory
from voice.errors import VoiceError
from voice.stt import WhisperTranscriber
from voice.kokoro_tts import KokoroSynthesizer
from voice.options import FEMALE, MALE

APP = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")


class KokoroRecorder(FakeKokoro):
    """
        KokoroRecorder: Kokoro simulado que agrupa los textos leídos por voz
        (por nombre de la interfaz: masculina / femenina)
    """

    IDS = {"em_alex": MALE, "ef_dora": FEMALE}

    def __init__(self):
        super().__init__()
        self.by_voice = {MALE: FakeVoice(), FEMALE: FakeVoice()}

    def create(self, text, voice, speed=1.0, lang="en-us"):
        self.by_voice[self.IDS[voice]].texts.append(text)
        return super().create(text, voice, speed, lang)


@pytest.fixture
def voice_app(monkeypatch):
    """
        voice_app(): devuelve una función que abre la app con Whisper diciendo `said`
        las dependencias se simulan para que la prueba corra sin modelos
    """
    monkeypatch.setenv("VOICE_ENABLED", "true")
    monkeypatch.setattr(factory, "find_spec", lambda name: object())
    monkeypatch.setenv("TTS_ENGINE", "kokoro")
    monkeypatch.setenv("TTS_DEFAULT_VOICE", MALE)
    monkeypatch.setenv("KOKORO_VOICE_MALE", "em_alex")
    monkeypatch.setenv("KOKORO_VOICE_FEMALE", "ef_dora")
    engine = KokoroRecorder()
    monkeypatch.setattr(KokoroSynthesizer, "_load_engine", lambda self: engine)
    voices = engine.by_voice
    st.cache_resource.clear()

    def open_app(*segments):
        model = FakeWhisper(list(segments))
        monkeypatch.setattr(WhisperTranscriber, "_load_model", lambda self: model)
        return AppTest.from_file(APP, default_timeout=30).run(), voices

    yield open_app
    st.cache_resource.clear()


def record(at):
    """
        record(): simula una grabación en el micrófono y ejecuta la app
    """
    at.audio_input[0].set_value(("voz.wav", make_wav(), "audio/wav")).run()
    assert not at.exception
    return at


def rendered(at):
    return " ".join(m.value for m in at.markdown)


def test_voice_message_is_answered_like_a_typed_one(voice_app):
    at, _ = voice_app(segment(" Hoy tuve un día pesado en la universidad"))
    record(at)
    assert "Hoy tuve un día pesado en la universidad" in rendered(at)
    assert "Mensaje de voz transcrito" in rendered(at)
    assert len(at.chat_message) >= 2
    # El micrófono se vació: un rerun no vuelve a enviar la misma grabación.
    messages = len(at.session_state.display_messages)
    at.run()
    assert len(at.session_state.display_messages) == messages


def test_risk_said_by_voice_activates_the_same_protocol(voice_app):
    at, _ = voice_app(segment(" Me quiero suicidar"))
    record(at)
    assert at.session_state.chat_session.safety_locked
    assert "Apoyo humano disponible" in rendered(at)


def test_silence_does_not_create_a_message(voice_app):
    at, _ = voice_app(segment(" Subtítulos realizados por la comunidad de Amara.org"))
    record(at)
    assert at.session_state.display_messages == []
    assert any("No pude entender" in w.value for w in at.warning)


def test_response_is_read_aloud_when_enabled(voice_app):
    at, voices = voice_app()
    at.toggle[0].set_value(True).run()
    at.chat_input[0].set_value("Me quiero suicidar").run()
    assert not at.exception
    voice = voices[MALE]                                    # voz por defecto
    assert voice.texts, "la respuesta debió sintetizarse"
    assert not voices[FEMALE].texts
    assert "988" not in voice.texts[0]                      # se deletrea, no
    assert "nueve ocho ocho" in voice.texts[0]              # "novecientos..."
    assert at.session_state.last_audio is not None


def test_voice_failure_never_blocks_the_text_answer(voice_app, monkeypatch):
    def broken(self):
        raise VoiceError("audio roto")

    at, _ = voice_app()
    monkeypatch.setattr(KokoroSynthesizer, "_load_engine", broken)
    at.toggle[0].set_value(True).run()
    at.chat_input[0].set_value("Hola").run()
    assert not at.exception
    assert len(at.session_state.display_messages) == 2
    assert any("audio roto" in w.value for w in at.warning)


def test_female_voice_can_be_selected_in_the_sidebar(voice_app):
    at, voices = voice_app()
    assert at.radio[0].value == MALE
    at.toggle[0].set_value(True).run()
    at.radio[0].set_value(FEMALE).run()
    at.chat_input[0].set_value("Hola").run()
    assert not at.exception
    assert voices[FEMALE].texts and not voices[MALE].texts
