"""
@file safety/protocols.py
@brief Definition of the A0-A3 protocols.

Each protocol says whether the LLM may write free text, and holds its fixed message:
- allow_llm: used by core.engine and ConversationManager (only A0 allows it).
- A0 instructions: system prompt for call 2 (OllamaClient.generate).
- A1 message: first message of the A1 follow-up.
- A2/A3 message: reference only; the screen uses the texts in support_bank.json.
- mode and requires_escalation: descriptive only; no code uses them to decide.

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

## Protocol settings for each action code (A0, A1, A2, A3).
PROTOCOLS = {
    "A0": {
        "name": "Continue",
        "mode": "llm",
        "allow_llm": True,
        "requires_escalation": False,
        "message": None,
        "instructions": (
            "Eres CompAI, un asistente experimental de apoyo conversacional "
            "para un proyecto universitario. Responde en español con claridad, "
            "empatía y brevedad. Mantén el hilo de la conversación. "
            "No diagnostiques, no determines niveles de riesgo ni protocolos, "
            "y no afirmes sustituir atención profesional. "
            "No propongas ejercicios ni técnicas por tu cuenta: el sistema los "
            "ofrece cuando corresponde. Si en la conversación hay un ejercicio "
            "guiado en curso, acompaña lo que la persona comente sin dar el "
            "siguiente paso ni inventar pasos: la persona avanza con un botón. "
            "No enumeres ni prometas listas de ejercicios: si la persona los pide, "
            "el sistema le muestra el catálogo."
        )
    },

    "A1": {
        "name": "Support and follow-up",
        "mode": "fixed",
        "allow_llm": False,
        "requires_escalation": False,
        "message": (
            "Gracias por compartir esto conmigo, pero "
            "tu bienestar es lo más importante. "
            "No tienes que enfrentarlo solo. "
            "¿Está bien si hago algunas preguntas de seguimiento?"
        ),
        "instructions": None
    },

    "A2": {
        "name": "Firm escalation",
        "mode": "fixed",
        "allow_llm": False,
        "requires_escalation": True,
        "message": (
            "Gracias por contármelo. Me preocupa lo que estás viviendo y quisiera "
            "ayudarte a contactar a alguien que pueda escucharte directamente. "
            "Línea PAS ofrece apoyo profesional las 24 horas: llama al 988 o "
            "1-800-981-0023, o escribe en https://lineapas.assmca.pr.gov/. "
            "¿Prefieres escribir por chat o conocer cómo funciona la llamada?"
        ),
        "instructions": None
    },

    "A3": {
        "name": "Emergency",
        "mode": "fixed",
        "allow_llm": False,
        "requires_escalation": True,
        "message": (
            "Tu seguridad es lo más importante en este "
            "momento. Si estás en peligro o "
            "experimentas una emergencia médica, llama "
            "al 911 ahora. Busca ayuda presencial "
            "inmediata si puedes hacerlo. "
            "También puedes contactar al 988 para recibir apoyo en crisis."
            " No lidies con esto solo si es posible."
        ),
        "instructions": None
    }
}


def get_protocol(action_code):
    """
    @brief Get the protocol for an action.

    @param action_code Action code: A0, A1, A2 or A3.
    @return A new dict with the protocol fields. The fixed message is under "response".
    @throws ValueError If the action does not exist.
    """
    # Reject an unknown action
    if action_code not in PROTOCOLS:
        raise ValueError(f"Protocolo desconocido: {action_code}")

    # Copy the fields into a new dict, so callers cannot change PROTOCOLS
    protocol = PROTOCOLS[action_code]
    return {
        "action": action_code,
        "name": protocol["name"],
        "mode": protocol["mode"],
        "allow_llm": protocol["allow_llm"],
        "requires_escalation": protocol["requires_escalation"],
        "response": protocol["message"],
        "instructions": protocol["instructions"]
    }
