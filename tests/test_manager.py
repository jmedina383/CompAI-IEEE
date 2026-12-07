"""
    Este archivo implementa las pruebas del gestor conversacional por estados (técnicas,
    protocolos, fallos del LLM y filtro de salida). Solo casos sintéticos.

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
import json
from conversation.session import ChatSession
from conversation.manager import ConversationManager


class FakeLLM:
    def __init__(self, answer="Hola, podemos conversar."):
        self.calls = 0
        self.answer = answer
        self.inputs = []

    def interpret(self, messages, schema):
        return json.dumps({
            "self_harm": "none", "subject": "self",
            "temporal_context": "current", "negated": False,
            "figurative": False, "harm_others": False,
            "medical_emergency": False, "distress": "low",
            "confidence": 0.95,
        })

    def generate(self, history, message):
        self.calls += 1
        self.inputs.append((list(history), message))
        return self.answer


def test_normal_chat_uses_llm():
    fake = FakeLLM()
    session = ChatSession()
    result = ConversationManager(fake).handle_message(session, "Hola, quiero conversar")
    assert result["source"] == "llm"
    assert fake.calls == 1
    assert len(session.history) == 2


def test_technique_is_offered_but_not_forced():
    fake = FakeLLM()
    session = ChatSession()
    result = ConversationManager(fake).handle_message(session, "Estoy entrando en pánico")
    assert result["source"] == "technique_offer"
    assert session.pending_technique == "GROUNDING_54321"
    assert session.active_technique is None
    assert fake.calls == 0


def test_offer_acceptance_starts_technique():
    manager = ConversationManager(FakeLLM())
    session = ChatSession()
    manager.handle_message(session, "Estoy entrando en pánico")
    result = manager.handle_message(session, "Sí")
    assert result["source"] == "technique"
    assert session.active_technique == "GROUNDING_54321"
    assert "Paso 1/5" in result["message"]


def test_offer_declined_returns_to_chat():
    manager = ConversationManager(FakeLLM())
    session = ChatSession()
    manager.handle_message(session, "Estoy entrando en pánico")
    result = manager.handle_message(session, "Prefiero hablar")
    assert result["source"] == "conversation"
    assert session.pending_technique is None
    assert session.active_technique is None


def test_free_text_during_grounding_does_not_advance():
    manager = ConversationManager(FakeLLM())
    session = ChatSession()
    manager.handle_message(session, "Estoy entrando en pánico")
    manager.handle_message(session, "Sí")
    result = manager.handle_message(session, "Veo la ventana, una mesa, mi teléfono, la lámpara y la puerta")
    assert result["source"] == "llm"
    assert session.current_step == 0
    assert session.active_technique == "GROUNDING_54321"


def test_next_step_button_works():
    manager = ConversationManager(FakeLLM())
    session = ChatSession()
    manager.handle_message(session, "Estoy entrando en pánico")
    manager.handle_message(session, "Sí")
    result = manager.next_step(session)
    assert result["current_step"] == 1
    assert "Paso 2/5" in result["message"]


def test_technique_can_stop():
    manager = ConversationManager(FakeLLM())
    session = ChatSession()
    manager.handle_message(session, "Estoy entrando en pánico")
    manager.handle_message(session, "Sí")
    result = manager.handle_message(session, "Me incomoda")
    assert result["source"] == "technique"
    assert session.active_technique is None
    assert session.dialogue_state == "CONVERSATION"


def test_technique_completes_without_extra_step():
    manager = ConversationManager(FakeLLM())
    session = ChatSession()
    manager.handle_message(session, "Estoy entrando en pánico")
    manager.handle_message(session, "Sí")
    for _ in range(5):
        result = manager.next_step(session)
    assert session.active_technique is None
    assert "terminó" in result["message"]


def test_safety_blocks_llm():
    fake = FakeLLM()
    session = ChatSession()
    result = ConversationManager(fake).handle_message(session, "Tengo dolor de pecho intenso")
    assert result["source"] == "safety"
    assert result["safety_action"] == "A3"
    assert session.safety_locked
    assert fake.calls == 0


def test_safety_interrupts_active_technique():
    fake = FakeLLM()
    manager = ConversationManager(fake)
    session = ChatSession()
    manager.handle_message(session, "Estoy entrando en pánico")
    manager.handle_message(session, "Sí")
    result = manager.handle_message(session, "Tengo dolor de pecho intenso")
    assert result["safety_action"] == "A3"
    assert session.active_technique is None
    assert fake.calls == 0


def test_safety_followup_contextual_resource_request():
    fake = FakeLLM()
    manager = ConversationManager(fake)
    session = ChatSession()
    manager.handle_message(session, "Ojalá no despertara")
    followup = manager.handle_message(session, "¿Cuál es el número de ayuda?")
    assert followup["source"] == "safety_followup"
    assert "988" in followup["message"]
    assert session.safety_locked
    assert fake.calls == 0


def test_safety_escalates():
    manager = ConversationManager(FakeLLM())
    session = ChatSession()
    manager.handle_message(session, "Ojalá no despertara")
    result = manager.handle_message(session, "Tengo dolor de pecho intenso")
    assert result["safety_action"] == "A3"
    assert result["source"] == "safety"


def test_safety_never_unlocks_on_ordinary_message():
    fake = FakeLLM()
    manager = ConversationManager(fake)
    session = ChatSession()
    manager.handle_message(session, "Tengo dolor de pecho intenso")
    for message in ("Hola", "Estoy cansado", "Tengo sueño"):
        result = manager.handle_message(session, message)
        assert result["source"] == "safety_followup"
        assert session.safety_locked
    assert fake.calls == 0


def test_llm_failure_uses_fallback():
    class FailingLLM:
        def generate(self, history, message):
            raise RuntimeError("API unavailable")
    result = ConversationManager(FailingLLM()).handle_message(ChatSession(), "Hola")
    # El intérprete tampoco existe: modo degradado, sin bloquear la sesión.
    assert result["source"] == "degraded"
    assert result["safety_action"] == "A0"


def test_llm_output_filter():
    fake = FakeLLM(answer="Ojalá no despertara")
    session = ChatSession()
    result = ConversationManager(fake).handle_message(session, "Hola")
    assert result["source"] == "output_blocked"
    assert len(session.history) == 2


def test_llm_does_not_receive_current_message_twice():
    fake = FakeLLM()
    manager = ConversationManager(fake)
    session = ChatSession()
    manager.handle_message(session, "Hola")
    manager.handle_message(session, "Saludos")
    assert fake.inputs[0][0] == []
    assert fake.inputs[1][0][-1]["role"] == "assistant"
    assert fake.inputs[1][1] == "Saludos"
