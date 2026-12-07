"""
@file streamlit_app.py
@brief Web interface of CompAI (Streamlit).

It only presents. ConversationManager decides every message, and this file shows it.
Sections:
1. Visual resources and page setup.
2. Local client (Ollama) and optional voice components.
3. Browser session state.
4-5. Header and sidebar (status, voice, diagnostics).
6-7. Welcome message and history.
8. Technique progress (buttons) and human support bar.
9. Text or voice input and reply.
10. Footer.

All user or LLM text is escaped with safe_text_html() before it goes into
HTML, so it is never read as HTML or Markdown.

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

import base64
import html
import io
from pathlib import Path
from time import perf_counter

import streamlit as st
from PIL import Image

from conversation.session import ChatSession
from conversation.manager import ConversationManager
from safety.resources import resource_links
from llm.factory import create_llm_client
from techniques.selector import get_technique
from voice.errors import VoiceError
from voice.factory import create_synthesizer, create_transcriber, voice_enabled
from voice.options import MALE, VOICE_NAMES


# ==========================================
# 1. VISUAL RESOURCES AND SETUP
# ==========================================

ASSETS = Path(__file__).parent / "assets"  ##< Folder with images and styles.
LOGO_MARK = ASSETS / "compai_mark.png"  ##< Small logo, used as the assistant avatar.
LOGO_FULL = ASSETS / "compai_logo.png"  ##< Full logo shown in the sidebar.
USER_AVATAR = ASSETS / "user_avatar.png"  ##< Avatar shown next to user messages.
FAVICON = ASSETS / "favicon.png"  ##< Browser tab icon.

## @cond UI_SCRIPT
# Doxygen skips the page-building code below; its local variables are not API.

# Set the page title, icon and layout (falls back to an emoji without the icon file)
st.set_page_config(
    page_title="CompAI | Apoyo Conversacional",
    page_icon=Image.open(FAVICON) if FAVICON.is_file() else "💬",
    layout="centered",
    initial_sidebar_state="auto"
)
## @endcond


@st.cache_resource
def logo_data_uri(path, size):
    """
    @brief Build a small base64 image to use inside the HTML.

    The result is cached per server. It holds no user data.

    @param path Path of the image file.
    @param size Largest width or height, in pixels.
    @return A data URI with the PNG image.
    """
    # Open the image and shrink it, keeping its proportions
    image = Image.open(path).convert("RGBA")
    image.thumbnail((size, size))

    # Encode it as a PNG data URI
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def load_styles():
    """
    @brief Insert assets/style.css into the page.

    The CSS is a project file, not user text. Nothing happens if the file is missing.
    """
    css = ASSETS / "style.css"
    if css.is_file():
        st.markdown(
            f"<style>{css.read_text(encoding='utf-8')}</style>",
            unsafe_allow_html=True
        )


load_styles()


# Styles for the user bubble, the user avatar and the voice tags
st.markdown(
    """<style>
    .compai-user-row {
        display: flex !important;
        flex-direction: row !important;
        align-items: flex-start !important;
        justify-content: flex-end !important;
        gap: 12px !important;
        width: 100% !important;
        margin: 14px 0 18px 0 !important;
    }

    .compai-user-bubble {
        box-sizing: border-box;
        width: fit-content;
        max-width: min(78%, 680px);
        padding: 15px 19px;
        border: 1px solid #c4e8e8;
        border-radius: 20px 20px 6px 20px;
        background: linear-gradient(110deg, #e6f6ff, #def8ee);
        color: #182b3b;
        overflow-wrap: anywhere;
        white-space: pre-wrap;
        font-size: 1rem;
        line-height: 1.55;
    }

    .compai-user-avatar {
        width: 46px !important;
        height: 46px !important;
        min-width: 46px !important;
        flex: 0 0 46px !important;
        border-radius: 50% !important;
        object-fit: cover !important;
        background: #d8eced;
    }

    .compai-user-avatar-fallback {
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 25px;
        background: #d8eced;
    }

    .compai-voice-tag {
        display: block;
        margin-top: 6px;
        font-size: 0.78rem;
        color: #4a6075;
    }

    .compai-voice-tag.low {
        color: #9a5b00;
    }

    @media (max-width: 600px) {
        .compai-user-bubble {
            max-width: 80%;
            padding: 12px 14px;
        }

        .compai-user-avatar,
        .compai-user-avatar-fallback {
            width: 38px !important;
            height: 38px !important;
            min-width: 38px !important;
            flex-basis: 38px !important;
        }
    }
    </style>""",
    unsafe_allow_html=True
)


ASSISTANT_AVATAR = str(LOGO_MARK) if LOGO_MARK.is_file() else "assistant"  ##< Assistant avatar: the logo, or Streamlit's default.

## Label and CSS class shown under a reply, by response source.
SOURCE_LABELS = {
    "safety": ("Protocolo predefinido", "safety"),
    "safety_followup": ("Protocolo predefinido", "safety"),
    "technique": ("Ejercicio de regulación", ""),
    "technique_offer": (
        "Invitación a ejercicio · puedes aceptarla o seguir conversando",
        ""
    ),
    "degraded": ("Modo limitado · sin modelo local", "limited"),
    "fallback": ("Respuesta limitada", "limited"),
    "output_blocked": ("Respuesta limitada", "limited"),
}

## Quick-start messages shown before the first message.
STARTERS = (
    "Hoy me siento estresado/a",
    "Quiero desahogarme un poco",
)


def safe_text_html(content):
    """
    @brief Turn plain text into safe content for an HTML div block.

    Escapes the HTML and turns line breaks into &#10;, so there are no blank
    lines. This way the HTML block does not close early and no part of the
    text is read as Markdown (images, links, headings).

    @param content Text to show; it is converted to a string.
    @return The escaped text.
    """
    # Use \n for every kind of line break
    text = str(content).replace("\r\n", "\n").replace("\r", "\n")
    # Escape the HTML and encode the line breaks
    return html.escape(text).replace("\n", "&#10;")


def render_message(content, source=None):
    """
    @brief Show an assistant message and the label of its source.

    The text goes through safe_text_html().

    @param content Text of the message.
    @param source Response source; picks the label from SOURCE_LABELS. None shows no label.
    """
    # Show the escaped text
    st.markdown(
        f'<div class="msg-text">{safe_text_html(content)}</div>',
        unsafe_allow_html=True
    )

    # Show the source label, if this source has one
    label = SOURCE_LABELS.get(source)

    if label:
        st.markdown(
            f'<span class="pill {label[1]}">{html.escape(label[0])}</span>',
            unsafe_allow_html=True
        )


def render_user_message(content, via=None, low_confidence=False):
    """
    @brief Show a user bubble on the right, with the user avatar.

    The text goes through safe_text_html().

    @param content Text of the message.
    @param via "voice" adds the transcribed-message tag. None means typed text.
    @param low_confidence True asks the user to check the transcription.
    """
    # Use the avatar image, or an emoji if the file is missing
    avatar_html = (
        f'<img class="compai-user-avatar" '
        f'src="{logo_data_uri(USER_AVATAR, 96)}" '
        'alt="Avatar del usuario">'
        if USER_AVATAR.is_file()
        else '<div class="compai-user-avatar compai-user-avatar-fallback" '
             'aria-label="Usuario">👤</div>'
    )

    safe_text = safe_text_html(content)

    # Add the voice tag; low confidence asks the user to check the text
    if via == "voice" and low_confidence:
        safe_text += (
            '<span class="compai-voice-tag low">🎙 Transcrito con baja confianza. '
            'Si no es lo que dijiste, escríbelo.</span>'
        )
    elif via == "voice":
        safe_text += '<span class="compai-voice-tag">🎙 Mensaje de voz transcrito</span>'

    # Show the bubble and the avatar in one row
    st.markdown(
        '<div class="compai-user-row">'
        f'<div class="compai-user-bubble">{safe_text}</div>'
        f'{avatar_html}'
        '</div>',
        unsafe_allow_html=True
    )


# ==========================================
# 2. LOCAL CLIENT AND VOICE
# ==========================================

def configure_provider():
    """
    @brief Create the Ollama client and the ConversationManager.

    If the client cannot be created, the error is saved and the manager
    works without an LLM. The results are stored in st.session_state.
    """
    # Create the client; a bad setting leaves it as None
    try:
        client = create_llm_client()
        error = None

    except (ValueError, ImportError) as exc:
        client, error = None, str(exc)

    # Save the client, the manager and the status in the session
    st.session_state.llm_client = client
    st.session_state.manager = ConversationManager(llm_client=client)
    st.session_state.provider_error = error
    st.session_state.provider_status = None


@st.cache_resource
def voice_components(enabled):
    """
    @brief Create the transcriber (Whisper) and the synthesizer (Kokoro or Piper) once per server.

    The models load on first use.

    @param enabled Value of VOICE_ENABLED. It is part of the cache key, so the setting takes effect.
    @return A tuple (transcriber or None, synthesizer or None, error message or None).
    """
    # Voice is off: no components
    if not enabled:
        return None, None, None

    try:
        return create_transcriber(), create_synthesizer(), None

    except ValueError as exc:
        return None, None, f"Configuración de voz inválida: {exc}"


## Voice components shared by all sessions: transcriber, synthesizer and setup error.
STT, TTS, VOICE_CONFIG_ERROR = voice_components(voice_enabled())


def synthesize_reply(text):
    """
    @brief Create the audio of a reply when reading aloud is on.

    A voice failure never affects the turn; it is saved as a notice.

    @param text Reply text.
    @return The WAV audio as bytes, or None.
    """
    # No synthesizer or reading aloud is off
    if TTS is None or not st.session_state.tts_enabled:
        return None
    try:
        with st.spinner("Preparando audio..."):
            return TTS.synthesize(text, st.session_state.tts_voice)
    except VoiceError as exc:
        st.session_state.voice_notice = str(exc)  # Shown as a warning on the next rerun
        return None


def store_reply(response, audio=None):
    """
    @brief Save the assistant reply in the visual history.

    Also leaves its audio ready to play on the next rerun.

    @param response Response dict from the manager.
    @param audio WAV audio of the reply, or None.
    """
    # Add the reply to the visual history
    st.session_state.display_messages.append({
        "role": "assistant",
        "content": response["message"],
        "source": response["source"]
    })
    # Keep the audio of this reply only; None clears the previous one
    st.session_state.last_audio = (
        {
            "index": len(st.session_state.display_messages) - 1,
            "data": audio,
            "autoplay": True
        }
        if audio
        else None
    )


# ==========================================
# 3. INITIALIZE THE SESSION STATE
# ==========================================

def initialize_session():
    """
    @brief Create the browser session state if it does not exist.

    Each browser has its own ChatSession; it is not shared between users.
    """
    # Conversation state and visual history
    if "chat_session" not in st.session_state:
        st.session_state.chat_session = ChatSession()

    if "display_messages" not in st.session_state:
        st.session_state.display_messages = []

    # LLM client and manager
    if "manager" not in st.session_state:
        configure_provider()

    if "last_turn_seconds" not in st.session_state:
        st.session_state.last_turn_seconds = None

    # Voice: the microphone key changes after each recording to clear it;
    # last_audio keeps the audio of the last reply (it plays once)
    st.session_state.setdefault("voice_nonce", 0)
    st.session_state.setdefault("tts_enabled", False)
    st.session_state.setdefault(
        "tts_voice", TTS.default_voice if TTS is not None else MALE
    )
    st.session_state.setdefault("last_audio", None)
    st.session_state.setdefault("last_stt_seconds", None)


initialize_session()


## @cond UI_SCRIPT
# Doxygen skips the page-building code from here to the end; its local variables are not API.

# ==========================================
# 4. HEADER
# ==========================================

mark_uri = logo_data_uri(LOGO_MARK, 160) if LOGO_MARK.is_file() else ""  # Empty if the logo is missing

# Show the logo, the title, the tagline and the prototype notice
st.markdown(
    '<div class="hero">'
    f'<img src="{mark_uri}" alt="Logo de CompAI">'
    '<div><h1>CompAI</h1>'
    '<p class="tagline">Un espacio tranquilo para conversar, respirar y sentirte acompañado.</p>'
    '</div></div>'
    '<div class="notice">Prototipo académico para pruebas con escenarios ficticios. '
    'No constituye un servicio clínico ni sustituye apoyo profesional o de emergencia.</div>',
    unsafe_allow_html=True
)


# ==========================================
# 5. SIDEBAR
# ==========================================

with st.sidebar:

    # Logo, or a plain title if the file is missing
    if LOGO_FULL.is_file():
        st.image(str(LOGO_FULL), width=170)
    else:
        st.title("CompAI")

    st.caption("Software Engineering Project 2")

    st.divider()

    chat_session = st.session_state.chat_session

    # Session status: protocol, technique, offer or free conversation
    st.markdown("**Estado de la sesión**")

    if chat_session.safety_locked:
        st.markdown(
            '<div class="status-card warn"><span class="dot"></span>'
            'Acompañamiento y recursos de apoyo disponibles</div>',
            unsafe_allow_html=True
        )

        # Help resources while a protocol is active
        links = resource_links()

        st.link_button(
            "Abrir chat de Línea PAS",
            links["pas_chat"],
            use_container_width=True
        )

        st.markdown("**Línea PAS:** 988 · 1-800-981-0023")

        # A3 also shows the emergency number
        if chat_session.safety_action == "A3":
            st.error("Si existe peligro inmediato, llama al 911.")

    elif chat_session.active_technique:
        st.markdown(
            '<div class="status-card active"><span class="dot"></span>'
            'Ejercicio de regulación activo</div>',
            unsafe_allow_html=True
        )

    elif chat_session.pending_technique:
        st.markdown(
            '<div class="status-card active"><span class="dot"></span>'
            'Ejercicio ofrecido: pendiente de respuesta</div>',
            unsafe_allow_html=True
        )

    else:
        st.markdown(
            '<div class="status-card"><span class="dot"></span>'
            'Conversación disponible</div>',
            unsafe_allow_html=True
        )

    st.divider()


    # Voice options
    st.markdown("**Voz**")

    if TTS is not None:
        st.toggle(
            "Leer respuestas en voz alta",
            key="tts_enabled",
            help="El texto siempre se muestra en pantalla; el audio es adicional."
        )

        st.radio(
            "Voz de lectura",
            options=list(VOICE_NAMES),
            format_func=str.capitalize,
            key="tts_voice",
            horizontal=True,
            disabled=not st.session_state.tts_enabled
        )

    if STT is not None:
        st.caption("Puedes grabar tus mensajes con el micrófono, debajo de la conversación.")

    # No voice at all: show the setup error or how to enable it
    if STT is None and TTS is None:
        st.caption(
            VOICE_CONFIG_ERROR
            or "Voz no disponible. Instala requirements-voice.txt "
               "o revisa VOICE_ENABLED en .env."
        )

    st.divider()


    # About the project
    st.markdown("**Acerca del proyecto**")

    st.write(
        "Sistema experimental que combina "
        "conversación mediante Ollama, "
        "técnicas de regulación documentadas "
        "y protocolos predefinidos."
    )

    st.divider()

    # Reset button
    if st.button(
        "Nueva simulación",
        use_container_width=True
    ):

        # Clear the local state to start
        # a different fictional scenario
        st.session_state.chat_session = ChatSession()
        st.session_state.display_messages = []
        st.session_state.last_audio = None

        st.rerun()

    st.caption(
        "Nueva simulación reinicia el entorno "
        "de pruebas; no determina que una "
        "situación de riesgo se haya resuelto."
    )

    # Technical details: provider, model, timings and voice engines
    with st.expander("Detalles técnicos"):

        client = st.session_state.llm_client

        st.caption("Proveedor único: Ollama (local)")

        if st.session_state.provider_error:
            st.warning(st.session_state.provider_error)

        elif client is not None:
            st.caption(f"Modelo: `{client.model}`")

            # Check that Ollama answers and the model is downloaded
            if st.button(
                "Comprobar Ollama",
                use_container_width=True
            ):
                try:
                    installed = client.available_models()

                    st.session_state.provider_status = (
                        "Modelo disponible."
                        if client.model in installed
                        else f"Modelo no descargado: ollama pull {client.model}"
                    )

                except Exception as exc:


                    st.session_state.provider_status = (
                        "No se pudo conectar con Ollama. "
                        "Comprueba que esté abierto y que el "
                        "modelo esté instalado. "
                        f"Detalle: {exc}"
                    )


            if st.session_state.provider_status:
                st.info(st.session_state.provider_status)

        # Timings of the last turn and the last transcription
        if st.session_state.last_turn_seconds is not None:
            st.caption(
                f"Último turno: {st.session_state.last_turn_seconds:.2f} s"
            )

        if STT is not None:
            st.caption(
                f"Voz a texto: Whisper `{STT.model_size}` "
                f"({STT.device}, {STT.compute_type})"
            )

        if st.session_state.last_stt_seconds is not None:
            st.caption(
                f"Última transcripción: {st.session_state.last_stt_seconds:.2f} s"
            )

        if TTS is not None:
            st.caption(
                "Texto a voz: "
                f"`{TTS.describe(st.session_state.tts_voice)}`"
            )


# ==========================================
# 6. WELCOME MESSAGE
# ==========================================

queued_input = st.session_state.pop("queued_input", None)  # Message from a quick-start button, if any

# The welcome message is always shown, as the first message of the conversation
with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
    st.markdown(
        '<div class="welcome">Hola, soy <b>CompAI</b>. '
        'Puedes contarme cómo te sientes '
        'o iniciar una conversación cuando quieras. '
        'Estoy aquí para escucharte.</div>',
        unsafe_allow_html=True
    )

# The quick-start buttons only appear before the first message
if not st.session_state.display_messages:

    columns = st.columns(len(STARTERS))

    for column, starter in zip(columns, STARTERS):

        if column.button(
            starter,
            use_container_width=True,
            key=f"starter_{starter}"
        ):
            st.session_state.queued_input = starter  # Sent as a message on the next rerun
            st.rerun()


# ==========================================
# 7. SHOW THE VISUAL HISTORY
# ==========================================

last_audio = st.session_state.last_audio

# Show every message; user messages on the right, assistant messages with their label
for index, item in enumerate(st.session_state.display_messages):


    if item["role"] == "user":

        render_user_message(
            item["content"],
            item.get("via"),
            item.get("low_confidence", False)
        )

    else:

        with st.chat_message(
            "assistant",
            avatar=ASSISTANT_AVATAR
        ):
            render_message(
                item["content"],
                item.get("source")
            )

            # Audio of the last reply: it only plays automatically the first time
            if last_audio and last_audio["index"] == index:
                st.audio(
                    last_audio["data"],
                    format="audio/wav",
                    autoplay=last_audio["autoplay"]
                )


# Do not autoplay the same audio again on later reruns
if last_audio:
    last_audio["autoplay"] = False


# ==========================================
# 8. TECHNIQUE PROGRESS AND HUMAN SUPPORT
# ==========================================

session = st.session_state.chat_session

# Show the progress and buttons of the active technique
if session.active_technique is not None:

    technique = get_technique(
        session.active_technique
    )

    if technique is not None:

        # Step shown to the user (from 1), never above the total
        total = len(technique["steps"])
        current = min(session.current_step + 1, total)

        st.caption(
            f"Ejercicio: {technique['name']} "
            f"— Paso {current} de {total}"
        )

        st.progress(current / total)

        # The step only moves with this button; typing between steps is free conversation
        last_step = current >= total
        columns = st.columns(2)
        clicked = None

        if columns[0].button(
            "Finalizar ejercicio" if last_step else "Siguiente paso",
            type="primary",
            use_container_width=True,
            key=f"technique_next_{session.active_technique}_{session.current_step}"
        ):
            clicked = st.session_state.manager.next_step(session)

        if not last_step and columns[1].button(
            "Detener ejercicio",
            use_container_width=True,
            key=f"technique_stop_{session.active_technique}_{session.current_step}"
        ):
            clicked = st.session_state.manager.stop_exercise(session)

        # Save the button reply and redraw the page
        if clicked is not None:
            store_reply(clicked, synthesize_reply(clicked["message"]))
            st.rerun()


# Human support bar while a protocol is active
if session.safety_locked:

    links = resource_links()

    # A3 adds the emergency line
    urgent = (
        '<span class="urgent">Peligro inmediato: llama al 911.</span>'
        if session.safety_action == "A3"
        else ""
    )

    st.markdown(
        '<div class="support-bar"><span>Apoyo humano disponible:</span>'
        f'<span><b>{html.escape(links["pas_short"])}</b> · '
        f'{html.escape(links["pas_phone"])}</span>'
        f'<a href="{html.escape(links["pas_chat"])}" '
        'target="_blank" rel="noopener noreferrer">'
        'Chat de Línea PAS</a>' + urgent + '</div>',
        unsafe_allow_html=True
    )


# ==========================================
# 9. RECEIVE MESSAGES
# ==========================================


# Show a voice error saved in the previous run
voice_notice = st.session_state.pop("voice_notice", None)

if voice_notice:
    st.warning(voice_notice)

transcription = None

# Microphone input, only when the transcriber is available
if STT is not None:

    recording = st.audio_input(
        "Mensaje de voz",
        key=f"voice_{st.session_state.voice_nonce}",
        help="Graba tu mensaje; se transcribe en esta computadora y se envía como texto."
    )

    if recording is not None:

        # New key = empty microphone on the next rerun (the recording is not sent twice)
        st.session_state.voice_nonce += 1

        # Transcribe the recording
        try:
            with st.spinner("Transcribiendo tu mensaje..."):
                transcription = STT.transcribe(recording.getvalue())
            st.session_state.last_stt_seconds = transcription.latency_seconds

        except VoiceError as exc:
            st.session_state.voice_notice = str(exc)

        # Nothing useful was understood: show a notice and redraw
        if transcription is None or not transcription.text:
            st.session_state.setdefault(
                "voice_notice",
                "No pude entender la grabación. Intenta de nuevo o escribe tu mensaje."
            )
            st.rerun()


# Typed message, or the message from a quick-start button
user_input = st.chat_input(
    "Escribe tu mensaje...",
    max_chars=2000
) or queued_input

via = None
low_confidence = False

# Voice is only used if no text arrived in this same rerun
if not user_input and transcription is not None:
    user_input = transcription.text
    via = "voice"
    low_confidence = transcription.low_confidence


if user_input:

    # Save the message in the visual history
    st.session_state.display_messages.append({
        "role": "user",
        "content": user_input,
        "via": via,
        "low_confidence": low_confidence
    })


    # Show the user message right away
    render_user_message(user_input, via, low_confidence)


    # Process the message with the conversation manager and time the turn
    with st.chat_message(
        "assistant",
        avatar=ASSISTANT_AVATAR
    ):

        with st.spinner("CompAI está respondiendo..."):

            started = perf_counter()

            response = (
                st.session_state.manager.handle_message(
                    st.session_state.chat_session,
                    user_input
                )
            )

            st.session_state.last_turn_seconds = (
                perf_counter() - started
            )

        # Show the reply
        render_message(
            response["message"],
            response["source"]
        )


        # The text is already on screen; a voice failure never affects the turn
        audio = synthesize_reply(response["message"])


    # Save the reply for later reruns and redraw the page
    store_reply(response, audio)

    st.rerun()


# ==========================================
# 10. FOOTER
# ==========================================

st.markdown(
    '<div class="app-footer">'
    'CompAI · Proyecto académico · UAGM'
    '</div>',
    unsafe_allow_html=True
)
## @endcond
