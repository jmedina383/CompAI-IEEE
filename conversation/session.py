"""
@file conversation/session.py
@brief State of one CompAI session.

ChatSession only stores the state (in memory, never on disk).
ConversationManager makes the decisions. Each method leaves the state
consistent; for example, no techniques are offered while a protocol is active.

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
from dataclasses import dataclass, field
from uuid import uuid4


OFFER_COOLDOWN_TURNS = 3   ##< Turns without a new exercise offer after a decline or a finished exercise.
HISTORY_LIMIT = 20         ##< Number of messages (user + assistant) kept in the history.


@dataclass
class ChatSession:
    """
    @brief State of the conversation, the safety protocol and the technique.

    dialogue_state is one of: CONVERSATION, OFFERING_TECHNIQUE, TECHNIQUE
    or SAFETY_FOLLOWUP.
    """

    session_id: str = field(default_factory=lambda: str(uuid4()))   ##< Unique id of the session.
    history: list[dict[str, str]] = field(default_factory=list)     ##< Messages, each a dict with "role" and "content".

    # --- Dialogue ---
    dialogue_state: str = "CONVERSATION"   ##< CONVERSATION, OFFERING_TECHNIQUE, TECHNIQUE or SAFETY_FOLLOWUP.
    pending_technique: str | None = None   ##< Offered technique, waiting for yes or no.
    active_technique: str | None = None    ##< Technique in progress.
    current_step: int = 0                  ##< Index (from 0) of the current step.
    technique_menu: bool = False           ##< True while the exercise menu is shown and waiting for a choice.

    # --- Safety ---
    safety_action: str = "A0"              ##< Current session action (only rises, except when A1 closes).
    safety_locked: bool = False            ##< True once A1, A2 or A3 is active.
    safety_reason: str | None = None       ##< Level or rule that started the protocol (R*, E1, E2...).
    followup_step: str | None = None       ##< A1 step: consent, passive, active, review or declined.
    followup_answers: dict[str, str] = field(default_factory=dict)   ##< A1 answers, under the keys "passive" and "active".
    followup_unclear: int = 0              ##< A1 answers in a row that were not understood.
    a1_return_eligible: bool = False       ##< True if A1 had no rule signals, so it may return to A0.
    support_state: object | None = None    ##< safety.support.SupportState (A2/A3 only).

    # --- Offers and degraded mode ---
    offer_cooldown: int = 0                ##< Turns left before a new offer; see OFFER_COOLDOWN_TURNS.
    degraded_notice_shown: bool = False    ##< True once the long limited-mode notice was shown.

    def add_message(self, role: str, content: str) -> None:
        """
        @brief Add a message to the history.

        Only the last HISTORY_LIMIT messages are kept.

        @param role Who wrote the message: "user" or "assistant".
        @param content Text of the message.
        """
        self.history.append({"role": role, "content": content})
        self.history = self.history[-HISTORY_LIMIT:]  # Drop the oldest messages

    def offer_technique(self, technique_id: str) -> None:
        """
        @brief Mark a technique as offered and wait for the answer.

        Clears any active technique and closes the menu.

        @param technique_id Id of the offered technique.
        @throws ValueError If a safety protocol is active.
        """
        # Block offers while a protocol is active
        if self.safety_locked:
            raise ValueError("Un protocolo activo impide ofrecer técnicas")

        # Save the offer and move to the offering state
        self.pending_technique = technique_id
        self.active_technique = None
        self.technique_menu = False
        self.current_step = 0
        self.dialogue_state = "OFFERING_TECHNIQUE"

    def show_technique_menu(self) -> None:
        """
        @brief Mark that the exercise menu was shown.

        @throws ValueError If a safety protocol is active.
        """
        # Block the menu while a protocol is active
        if self.safety_locked:
            raise ValueError("Un protocolo activo impide ofrecer técnicas")

        # Clear any offer or technique and wait for a choice
        self.pending_technique = None
        self.active_technique = None
        self.current_step = 0
        self.technique_menu = True
        self.dialogue_state = "OFFERING_TECHNIQUE"

    def close_technique_menu(self) -> None:
        """
        @brief Close the menu without a choice.

        Returns to CONVERSATION if no protocol and no technique are active.
        """
        self.technique_menu = False
        if not self.safety_locked and self.active_technique is None:
            self.dialogue_state = "CONVERSATION"

    def decline_technique(self) -> None:
        """
        @brief Discard the offered technique.

        Starts the cooldown so no new offer is made right away, and returns
        to CONVERSATION.
        """
        self.pending_technique = None
        self.offer_cooldown = OFFER_COOLDOWN_TURNS
        self.dialogue_state = "CONVERSATION"

    def start_technique(self, technique_id: str) -> None:
        """
        @brief Start a technique from its first step.

        @param technique_id Id of the technique to start.
        @throws ValueError If a safety protocol is active.
        """
        # Block techniques while a protocol is active
        if self.safety_locked:
            raise ValueError("Un protocolo activo impide iniciar técnicas")

        # Set the technique as active at step 0
        self.pending_technique = None
        self.active_technique = technique_id
        self.technique_menu = False
        self.current_step = 0
        self.dialogue_state = "TECHNIQUE"

    def advance_step(self) -> None:
        """
        @brief Move to the next step of the active technique.

        @throws ValueError If there is no active technique.
        """
        if self.active_technique is None:
            raise ValueError("No hay una técnica activa")
        self.current_step += 1

    def stop_technique(self) -> None:
        """
        @brief End the active technique.

        Starts the cooldown. If no protocol is active, returns to CONVERSATION.
        """
        # Clear the technique and start the cooldown
        self.active_technique = None
        self.offer_cooldown = OFFER_COOLDOWN_TURNS
        self.current_step = 0

        # Keep SAFETY_FOLLOWUP if a protocol is active
        if not self.safety_locked:
            self.dialogue_state = "CONVERSATION"

    def close_low_risk_clarification(self) -> None:
        """
        @brief Close A1 and return to A0.

        Only allowed when there were no rule signals and both questionnaire
        answers were "no". It is never used in A2/A3. Clears all the safety
        and follow-up fields.

        @throws ValueError In any other case.
        """
        # Check that A1 can return to A0
        if self.safety_action != "A1" or not self.a1_return_eligible:
            raise ValueError("El protocolo no permite volver a A0 automáticamente")
        if self.followup_answers.get("passive") != "no" or self.followup_answers.get("active") != "no":
            raise ValueError("Aclaración incompleta")

        # Reset the safety state to A0
        self.safety_action = "A0"
        self.support_state = None
        self.safety_locked = False
        self.safety_reason = None

        # Reset the A1 questionnaire
        self.followup_step = None
        self.followup_answers.clear()
        self.followup_unclear = 0
        self.a1_return_eligible = False

        self.dialogue_state = "CONVERSATION"

    def activate_safety(self, action: str, reason: str | None = None, reset_support=True) -> None:
        """
        @brief Activate A1, A2 or A3 and lock the session.

        Cancels techniques and restarts the questionnaire. It does not
        compare priorities; the caller does that.

        @param action Safety action: A1, A2 or A3.
        @param reason Level or rule that started the protocol.
        @param reset_support False keeps the support state when A2 rises to A3.
        @throws ValueError If the action is not A1, A2 or A3.
        """
        # Validate the action
        if action not in ("A1", "A2", "A3"):
            raise ValueError("Acción de seguridad inválida")

        # Lock the session with the new action
        self.safety_action = action
        self.safety_locked = True
        self.safety_reason = reason
        if reset_support:
            self.support_state = None

        # Restart the A1 questionnaire; other actions do not use it
        self.followup_step = "consent" if action == "A1" else None
        self.followup_answers.clear()
        self.followup_unclear = 0
        self.a1_return_eligible = False

        # Cancel any offer, technique or menu
        self.pending_technique = None
        self.active_technique = None
        self.current_step = 0
        self.technique_menu = False

        self.dialogue_state = "SAFETY_FOLLOWUP"
