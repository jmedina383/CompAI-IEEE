"""
    Este archivo implementa las pruebas de humo de la interfaz Streamlit: carga y responde
    un turno sin Ollama (modo degradado) y escapa el texto del usuario.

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
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")


def test_app_loads_and_answers_without_exceptions():
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    at.chat_input[0].set_value("Hola, hoy tengo examen").run()
    assert not at.exception
    # El mensaje del usuario se dibuja con HTML propio; la respuesta, como chat_message.
    assert any("Hola, hoy tengo examen" in m.value for m in at.markdown)
    assert len(at.chat_message) >= 2   # bienvenida + respuesta


def test_welcome_message_stays_after_first_message():
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert any("Hola, soy <b>CompAI</b>" in m.value for m in at.markdown)
    assert len(at.button) >= 2         # botones de inicio rápido
    at.chat_input[0].set_value("Hola").run()
    assert not at.exception
    assert any("Hola, soy <b>CompAI</b>" in m.value for m in at.markdown)
    assert not any(b.key and b.key.startswith("starter_") for b in at.button)


def test_app_shows_support_bar_when_protocol_active():
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.chat_input[0].set_value("Me quiero suicidar").run()
    assert not at.exception
    assert any("Apoyo humano disponible" in m.value for m in at.markdown)


def test_user_text_is_escaped():
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.chat_input[0].set_value("<script>alert(1)</script>").run()
    assert not at.exception
    rendered = " ".join(m.value for m in at.markdown)
    assert "<script>" not in rendered and "&lt;script&gt;" in rendered


def _button(at, prefix):
    """
        _button(): botón cuya key empieza con prefix, o None
    """
    return next((b for b in at.button if b.key and b.key.startswith(prefix)), None)


def test_technique_buttons_advance_and_stop():
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.chat_input[0].set_value("Hoy me siento estresado/a").run()
    at.chat_input[0].set_value("Dale").run()
    assert not at.exception
    assert _button(at, "technique_next_") is not None
    # Texto libre entre pasos: el paso no cambia.
    at.chat_input[0].set_value("Cansancio").run()
    assert at.session_state.chat_session.current_step == 0
    _button(at, "technique_next_").click().run()
    assert not at.exception
    assert at.session_state.chat_session.current_step == 1
    assert any("Paso 2/3" in m.value for m in at.markdown)
    _button(at, "technique_stop_").click().run()
    assert at.session_state.chat_session.active_technique is None
    assert _button(at, "technique_next_") is None


def test_markdown_in_messages_is_not_rendered():
    # Con una línea en blanco el texto salía del <div> y se renderizaba como
    # markdown: una imagen hacía una petición a cualquier URL.
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.chat_input[0].set_value("hola\n\n![x](//evil.example/p.png)\n\n# Titulo").run()
    assert not at.exception
    bubbles = [m.value for m in at.markdown if m.value.startswith('<div class="compai-user-row">')]
    assert bubbles and all("\n" not in b for b in bubbles)
    assert "&#10;&#10;![x](//evil.example/p.png)" in bubbles[-1]
    for message in at.markdown:
        if message.value.startswith('<div class="msg-text">'):
            assert "\n\n" not in message.value
