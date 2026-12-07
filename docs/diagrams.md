# CompAI Diagrams

Diagrams in Mermaid (GitHub draws them automatically). Function and file names are the real ones, so each diagram can be followed in the code. A PNG copy of each diagram is in [`docs/img/`](img/).

The app talks to users in Spanish, so literal UI texts (buttons, sample messages) are kept in Spanish, with their English meaning next to them.

1. [General system flow](#1-general-system-flow)
2. [Module architecture](#2-module-architecture)
3. [Path of a message: `handle_message()`](#3-path-of-a-message-handle_message)
4. [Safety engine: `process_message()`](#4-safety-engine-process_message)
5. [Session states](#5-session-states)
6. [A1 follow-up and escalation](#6-a1-follow-up-and-escalation)
7. [Guided technique with buttons](#7-guided-technique-with-buttons)
8. [LLM call 2 and output filter](#8-llm-call-2-and-output-filter)
9. [UML class diagram](#9-uml-class-diagram)

---

## 1. General system flow

One-page view: what happens to a message from the moment the person types it (or records it) until they see the reply. Diagrams 3 to 8 show each part in detail.

```mermaid
flowchart TD
    IN(["The person types or records a message"]) --> V{"Is it a recording?"}
    V -- "yes" --> STT["WhisperTranscriber.transcribe()<br/>speech to text, on the computer"]
    V -- "no" --> HM
    STT --> HM["ConversationManager.handle_message()"]

    HM --> ENG["Safety engine: process_message()<br/>regex rules + LLM call 1<br/>(on every turn)"]
    ENG --> ACT{"Session action"}

    ACT -- "A1" --> A1["Fixed questionnaire<br/>with 2 questions"]
    ACT -- "A2 / A3" --> A23["Support with texts from<br/>support_bank.json + Línea PAS · 988 · 911"]
    ACT -- "A0" --> R{"Which route applies?"}

    R -- "asks for exercises or<br/>a technique is running" --> TQ["Catalog menu<br/>or technique step"]
    R -- "shows distress" --> OF["Offers a technique<br/>(waits for a yes)"]
    R -- "LLM interpreter down" --> DEG["Limited mode: rule-based technique<br/>or fixed notice with 988 / 911"]
    R -- "conversation" --> L2["LLM call 2: generate()"]

    L2 --> FIL{"check_output()<br/>is the text safe?"}
    FIL -- "yes" --> TXT["LLM text"]
    FIL -- "no" --> FIX["Fixed text"]

    A1 --> OUT
    A23 --> OUT
    TQ --> OUT
    OF --> OUT
    DEG --> OUT
    TXT --> OUT
    FIX --> OUT
    OUT["Reply on screen<br/>safe_text_html(): always plain text"] --> TTS{"Is read-aloud<br/>turned on?"}
    TTS -- "yes" --> AUD(["Kokoro or Piper<br/>reads the reply"])
    TTS -- "no" --> FIN(["End of turn"])
    AUD --> FIN
```

Key ideas:

- The safety engine runs **before** any other route. Once a protocol is active (A1, A2 or A3), the session action only goes up.
- The LLM is used in two places: call 1 extracts signals (it never lowers the rule action), and call 2 writes free text **only in A0**, always through the filter.
- Voice is an adapter: the transcription goes through the same `handle_message()`, and the synthesizer only reads replies that were already decided.

---

## 2. Module architecture

Arrows show who uses whom. The LLM is only reached from two places: the interpreter (call 1) and generation in A0 (call 2). No A1, A2 or A3 text comes from the LLM.

```mermaid
flowchart LR
    subgraph IU["Input and output"]
        WEB["streamlit_app.py<br/>web interface"]
        CLI["main.py<br/>diagnostic console"]
        VOZ["voice/<br/>Whisper (STT) · Kokoro/Piper (TTS)"]
    end

    subgraph CONV["Conversation"]
        MGR["conversation/manager.py<br/>ConversationManager"]
        SES["conversation/session.py<br/>ChatSession (memory only)"]
        VOC["conversation/vocabulary.py<br/>yes / no / stop / repeat"]
    end

    subgraph SEG["Safety"]
        ENG["core/engine.py<br/>process_message()"]
        DET["safety/detector.py + rules.py<br/>regex rules"]
        INT["llm/interpreter.py<br/>call 1: JSON signals"]
        PRO["safety/protocols.py<br/>A0-A3"]
        SUP["safety/support.py<br/>+ support_bank.json"]
        FIL["safety/output_filter.py"]
        RES["safety/resources.py<br/>Línea PAS · 988 · 911"]
    end

    subgraph BIEN["Well-being"]
        DIS["distress/<br/>distress level"]
        TEC["techniques/<br/>catalog and steps"]
    end

    subgraph MOD["Local model"]
        OLL["llm/ollama_client.py"]
        OLLAMA[("Ollama<br/>qwen3:4b")]
    end

    WEB --> MGR
    CLI --> MGR
    WEB <--> VOZ
    MGR --> SES
    MGR --> VOC
    MGR --> ENG
    ENG --> DET
    ENG --> INT
    ENG --> PRO
    INT --> OLL
    MGR --> SUP
    MGR --> FIL
    MGR --> DIS
    MGR --> TEC
    MGR -- "call 2 (A0 only)" --> OLL
    SUP --> RES
    FIL --> RES
    OLL --> OLLAMA
```

---

## 3. Path of a message: `handle_message()`

The decisions follow the order in the code. The safety engine runs **before** any other route, on every turn: neither a running exercise nor the menu can skip it.

```mermaid
flowchart TD
    A(["User message<br/>(text or transcribed voice)"]) --> B{"Empty?"}
    B -- "yes" --> B1["Asks the user to type a message"]
    B -- "no" --> C["_evaluate()<br/>safety engine (diagram 4)"]
    C --> D{"Session locked<br/>by a protocol?"}
    D -- "yes" --> D1["_safety_followup()<br/>A1 questionnaire · A2/A3 support"]
    D -- "no" --> E{"New action<br/>other than A0?"}
    E -- "A2 / A3" --> E1["activate_safety()<br/>start_support(): text from support_bank.json"]
    E -- "A1" --> E2["activate_safety()<br/>fixed A1 text"]
    E -- "A0" --> F{"Exercise menu<br/>open?"}
    F -- "yes" --> F1["_menu()<br/>choose · close · keep talking"]
    F -- "no" --> G{"Asks for exercises?<br/>(with an active technique: asks for another)"}
    G -- "yes" --> G1["_show_menu()<br/>numbered catalog, no LLM"]
    G -- "no" --> H{"Active technique?"}
    H -- "yes" --> H1["_technique()<br/>stop · repeat · button hint · conversation"]
    H -- "no" --> I{"Technique offered?"}
    I -- "yes" --> I1["_offer()<br/>accepts · declines · other topic"]
    I -- "no" --> J{"Interpreter down?<br/>(degraded mode)"}
    J -- "yes" --> J1["_degraded_reply()<br/>rule-based offer or fixed notice"]
    J -- "no" --> K["_ordinary()<br/>offer a technique? if not, call 2"]
```

---

## 4. Safety engine: `process_message()`

The rules set a **minimum** action; the LLM can only raise it. If the LLM fails or returns something invalid, the rule action stays and the session enters degraded mode (no free text).

```mermaid
flowchart TD
    M(["Message + last turns"]) --> R["detect_risk()<br/>regex rules: R1-R4, E1, E2, ambiguous"]
    R --> RA["Rule action<br/>(minimum)"]
    RA --> Q{"LLM client<br/>available?"}
    Q -- "no" --> DEG["source = rules_only<br/>degraded mode"]
    Q -- "yes" --> L1["Call 1: interpret()<br/>JSON with a strict schema"]
    L1 --> V{"Valid JSON?"}
    V -- "no / error" --> DEG
    V -- "yes" --> S["LLM signal → LLM action<br/>· about others, negated or figurative → R0<br/>· risk to a third person → A1<br/>· medical emergency → A3 (E1)<br/>· literal harm to others → A3 (E2)"]
    S --> MAX["action = max(rules, LLM)<br/>never below the rules"]
    MAX --> U{"A0 with self-harm,<br/>unknown subject and literal?"}
    U -- "yes" --> U1["Raise to A1"]
    U -- "no" --> P
    U1 --> P
    DEG --> P["get_protocol(action)"]
    P --> OUT(["EngineResult<br/>allow_llm = A0 and not degraded"])
```

| Action | When | Reply |
|---|---|---|
| A0 | No signal | Conversation (call 2, filtered) or a technique offer |
| A1 | Ambiguous signal or passive ideation | Fixed questionnaire with 2 questions |
| A2 | Active ideation or self-harm | Support written by people + Línea PAS / 988 |
| A3 | Plan, medical emergency (E1) or harm to others (E2) | Support written by people + 911 |

---

## 5. Session states

`ChatSession.dialogue_state`. Once a protocol is active, the session does not go back to free conversation, with one exception: an A1 that came only from the LLM (no rules) where the person answers "no" to both questions.

```mermaid
stateDiagram-v2
    [*] --> CONVERSATION

    CONVERSATION --> OFFERING_TECHNIQUE: distress detected (offer)<br/>or asks for exercises (menu)
    OFFERING_TECHNIQUE --> TECHNIQUE: accepts the offer or picks from the menu
    OFFERING_TECHNIQUE --> CONVERSATION: declines or other topic

    TECHNIQUE --> TECHNIQUE: Next step button<br/>or free text (the step does not change)
    TECHNIQUE --> CONVERSATION: last step, Stop button<br/>or types "detener" (stop)
    TECHNIQUE --> OFFERING_TECHNIQUE: asks for another exercise

    CONVERSATION --> SAFETY_FOLLOWUP: action A1, A2 or A3
    OFFERING_TECHNIQUE --> SAFETY_FOLLOWUP: action A1, A2 or A3
    TECHNIQUE --> SAFETY_FOLLOWUP: action A1, A2 or A3<br/>(cancels the exercise)

    SAFETY_FOLLOWUP --> SAFETY_FOLLOWUP: the action only goes up
    SAFETY_FOLLOWUP --> CONVERSATION: A1 without rules and two "no"
```

---

## 6. A1 follow-up and escalation

`_a1_followup()` and `support_turn()`. None of these messages is written by the LLM. "No estoy seguro" (I'm not sure) is a valid answer, but it never allows a return to A0, and two answers that are not understood do not cause a loop.

```mermaid
stateDiagram-v2
    [*] --> consent: A1 starts

    consent --> passive: accepts the questions
    consent --> declined: declines (or 2 unclear answers)

    passive --> active: answers "have you wished to die<br/>or to sleep and not wake up?"

    active --> A2: yes to "thoughts of hurting<br/>yourself or taking your life?"
    active --> A0: no and no, and the A1 did not come from rules
    active --> review: any other combination

    review --> review: fixed support without repeating text
    declined --> declined: fixed support without repeating text

    A2 --> A3: the risk rises (plan, E1, E2)

    note right of consent
        A message with more risk escalates
        right away from any step.
        Asking for resources shows them and
        repeats the pending question.
    end note

    note right of A2
        A2 and A3: support_turn() reduces the message
        to one intent from a closed set and
        picks a text from support_bank.json.
    end note

    A0 --> [*]
```

---

## 7. Guided technique with buttons

The step only moves forward with the button; anything typed between steps is conversation. Every typed message goes through the safety engine first.

```mermaid
sequenceDiagram
    actor P as Person
    participant UI as streamlit_app.py
    participant M as ConversationManager
    participant S as Safety engine
    participant L as LLM (call 2)

    P->>UI: "Hoy me siento estresado" (I feel stressed today)
    UI->>M: handle_message()
    M->>S: process_message()
    S-->>M: A0, low distress
    M-->>UI: offers affect labeling
    P->>UI: "Dale" (OK)
    UI->>M: handle_message()
    M-->>UI: Step 1/3 + buttons

    P->>UI: "Cansancio" (tiredness), free text
    UI->>M: handle_message()
    M->>S: process_message()
    S-->>M: A0
    M->>L: generate() with the history
    L-->>M: reply
    M-->>UI: filtered reply (the step does not change)

    P->>UI: «Siguiente paso» button (Next step)
    UI->>M: next_step()
    M-->>UI: Step 2/3

    P->>UI: «Detener ejercicio» button (Stop exercise)
    UI->>M: stop_exercise()
    M-->>UI: "Detenemos el ejercicio" (we stop the exercise)

    Note over P,M: If a typed message carries risk,<br/>the engine cancels the technique and starts the protocol.
```

---

## 8. LLM call 2 and output filter

`_llm_reply()`. The model text is only shown if it passes the engine gate and the filter. Otherwise a fixed text is used and the cause is logged to the `compai` logger, never with the user's text.

```mermaid
flowchart TD
    A(["Message in A0"]) --> B{"allow_llm?<br/>(engine gate)"}
    B -- "no" --> F1["Fixed text<br/>source = fallback"]
    B -- "yes" --> C["generate()<br/>A0 system prompt + last 12 messages"]
    C --> D{"Exception<br/>(Ollama down, timeout)?"}
    D -- "yes" --> F1
    D -- "no" --> E["check_output()"]
    E --> G{"Blocked?<br/>risk · diagnosis · medication<br/>promises · role · unapproved<br/>URL or phone · prompt leak"}
    G -- "yes" --> F2["Fixed text<br/>source = output_blocked"]
    G -- "no" --> OK(["LLM text<br/>source = llm"])
    F1 --> LOG["compai logger: cause<br/>(without the user's text)"]
    F2 --> LOG
    OK --> UI["safe_text_html()<br/>shown as plain text"]
    F1 --> UI
    F2 --> UI
```

During an exercise, the fixed text is an exercise acknowledgment ("Gracias por compartirlo. Cuando quieras continuar, presiona «Siguiente paso»", meaning "Thanks for sharing. When you want to continue, press Next step") instead of the generic notice.

---

## 9. UML class diagram

The project has few classes: much of the logic lives in module functions. For that reason, the most important modules appear as classes with the `«module»` stereotype and their public functions. Real classes are marked `«dataclass»` when they are one. `+` is public and `-` is private (name starting with `_`).

Relationships: `o--` aggregation (an attribute that may be missing), `*--` composition (the object creates and owns the other), `..>` dependency (uses, creates or returns), `--|>` inheritance.

### 9.1 Core: conversation, safety and LLM

```mermaid
classDiagram
    direction TB

    class ConversationManager {
        +llm: OllamaClient | None
        +safety_engine: Callable
        +handle_message(session, message) dict
        +next_step(session) dict | None
        +stop_exercise(session) dict | None
        +show_current_step(session) str
        +make_response(text, session, source) dict
        -_evaluate(session, message) EngineResult
        -_safety_followup(session, message, risk) dict
        -_a1_followup(session, message) dict
        -_technique(session, message, evaluated) dict
        -_show_menu(session, message) dict
        -_menu(session, message, evaluated) dict
        -_offer(session, message, evaluated) dict
        -_ordinary(session, message, offer_allowed, evaluated) dict
        -_llm_reply(session, message, evaluated, fallback_text) dict
        -_degraded_reply(session, message) dict
        -_send(session, text, source, message) dict
    }

    class ChatSession {
        <<dataclass>>
        +session_id: str
        +history: list~dict~
        +dialogue_state: str
        +pending_technique: str | None
        +active_technique: str | None
        +current_step: int
        +technique_menu: bool
        +safety_action: str
        +safety_locked: bool
        +safety_reason: str | None
        +followup_step: str | None
        +followup_answers: dict
        +followup_unclear: int
        +a1_return_eligible: bool
        +support_state: SupportState | None
        +offer_cooldown: int
        +degraded_notice_shown: bool
        +add_message(role, content) None
        +offer_technique(technique_id) None
        +show_technique_menu() None
        +close_technique_menu() None
        +decline_technique() None
        +start_technique(technique_id) None
        +advance_step() None
        +stop_technique() None
        +close_low_risk_clarification() None
        +activate_safety(action, reason, reset_support) None
    }

    class SupportState {
        <<dataclass>>
        +action: str
        +kind: str
        +turn: int
        +last_q: str
        +last_channel: str
        +ladder_idx: int
        +counters: dict
        +history: list
        +core_gap: int
        +unclear_streak: int
        +refusals: int
        +calm_signals: int
        +facts: set
        +person_yes: bool
        +contacted: bool
        +log: list
    }

    class OllamaClient {
        +model: str
        +base_url: str
        +timeout_seconds: int
        +max_output_tokens: int
        +context_length: int
        +last_latency_seconds: float | None
        +available_models() list~str~
        +interpret(messages, schema) str
        +generate(history, message) str
    }

    class EngineResult {
        <<dataclass>>
        +action: str
        +response: str | None
        +allow_llm: bool
        +risk_level: str
        +distress: str
        +requires_clarification: bool
        +source: str
        +details: dict | None
        +degraded: bool
    }

    class Decision {
        <<dataclass>>
        +risk_level: str
        +action: str
        +extra: str | None
        +distress: str
        +rule_ids: list
        +source: str
        +requires_clarification: bool
        +trace: dict
    }

    class FilterResult {
        <<dataclass>>
        +ok: bool
        +reasons: list
    }

    class engine["core.engine"] {
        <<module>>
        +process_message(message, llm_client, history) EngineResult
    }

    class interpreter["llm.interpreter"] {
        <<module>>
        +SCHEMA: dict
        +interpret(message, llm_call, rules_fn, history) Decision
        +parse_interpretation(raw) dict | None
        +build_messages(message, history) list
    }

    class detector["safety.detector"] {
        <<module>>
        +detect_risk(message) dict
        +find_matches(message, rules) list
    }

    class protocols["safety.protocols"] {
        <<module>>
        +PROTOCOLS: dict
        +get_protocol(action_code) dict
    }

    class support["safety.support"] {
        <<module>>
        +BANK: dict
        +start_support(action, kind) tuple
        +support_turn(state, message, risk_action, risk_kind, intent, explicit_risk) str
        +classify_intent(message) tuple
        +resolve_intent(message, llm_intent) tuple
    }

    class output_filter["safety.output_filter"] {
        <<module>>
        +check_output(text) FilterResult
    }

    class distress["distress.classifier"] {
        <<module>>
        +classify_distress(message) dict
        +combine_distress(regex_level, llm_label, llm_confidence) str
    }

    class techniques["techniques.selector"] {
        <<module>>
        +select_technique(distress_level, safety_action, technique_id) dict | None
        +get_technique(technique_id) dict | None
        +get_technique_step(technique, step_index) dict | None
    }

    ConversationManager ..> ChatSession : receives it on each call
    ConversationManager "1" o-- "0..1" OllamaClient : llm (call 2)
    ConversationManager ..> engine : safety_engine
    ConversationManager ..> support : A2 / A3
    ConversationManager ..> output_filter : filters call 2
    ConversationManager ..> distress : offer a technique?
    ConversationManager ..> techniques : menu and steps
    ChatSession "1" o-- "0..1" SupportState : support_state
    support ..> SupportState : creates and updates
    engine ..> interpreter : interpret()
    engine ..> protocols : get_protocol()
    engine ..> EngineResult : returns
    engine ..> OllamaClient : interpret() (call 1)
    interpreter ..> detector : detect_risk()
    interpreter ..> Decision : returns
    output_filter ..> detector : detect_risk()
    output_filter ..> FilterResult : returns
    distress ..> detector : find_matches()
```

`ConversationManager` does not store the session: it receives it on each call. This way the web interface keeps one `ChatSession` per browser and the console keeps one per run.

### 9.2 Interface, voice and diagnostics

```mermaid
classDiagram
    direction TB

    class streamlit_app["streamlit_app"] {
        <<script>>
        +STT: WhisperTranscriber | None
        +TTS: KokoroSynthesizer | PiperSynthesizer | None
        +configure_provider() None
        +synthesize_reply(text) bytes | None
        +store_reply(response, audio) None
        +render_message(content, source) None
        +render_user_message(content, via, low_confidence) None
        +safe_text_html(content) str
    }

    class voice_factory["voice.factory"] {
        <<module>>
        +voice_enabled() bool
        +create_transcriber() WhisperTranscriber | None
        +create_synthesizer() KokoroSynthesizer | PiperSynthesizer | None
    }

    class WhisperTranscriber {
        +model_size: str
        +device: str
        +compute_type: str
        +language: str | None
        +download_root: str | None
        +max_seconds: float
        -_model
        +transcribe(audio_bytes) Transcription
        -_load_model()
    }

    class Transcription {
        <<dataclass>>
        +text: str
        +duration_seconds: float
        +latency_seconds: float
        +low_confidence: bool
    }

    class KokoroSynthesizer {
        +engine: str = "Kokoro"
        +model_path: Path
        +voices_path: Path
        +voice_ids: dict
        +lang: str
        +speed: float
        +default_voice: str
        +last_latency_seconds: float | None
        -_engine
        +describe(voice) str
        +synthesize(text, voice) bytes | None
        -_load_engine()
    }

    class PiperSynthesizer {
        +engine: str = "Piper"
        +voice_paths: dict
        +default_voice: str
        +length_scale: float
        +last_latency_seconds: float | None
        -_voices: dict
        +describe(voice) str
        +synthesize(text, voice) bytes | None
        -_load_voice(name)
    }

    class speech_text["voice.speech_text"] {
        <<module>>
        +to_speech_text(text) str
        +spell_digits(number) str
    }

    class VoiceError
    class Exception

    class DiagnosticRunner {
        +trace: bool
        +entries: list
        +llm: TracedLLM | None
        +session: ChatSession
        +manager: ConversationManager
        +run(message, expected) dict
        +button(action) dict | None
        +reset() None
        -_engine(message, llm_client, history) EngineResult
    }

    class TracedLLM {
        +client: OllamaClient
        +entries: list
        +model: str
        +interpret(messages, schema) str
        +generate(history, message) str
    }

    class ConversationManager
    class ChatSession
    class OllamaClient

    streamlit_app ..> ConversationManager : handle_message()
    streamlit_app ..> ChatSession : one per browser
    streamlit_app ..> voice_factory : creates STT and TTS
    voice_factory ..> WhisperTranscriber : creates
    voice_factory ..> KokoroSynthesizer : creates (default)
    voice_factory ..> PiperSynthesizer : creates (TTS_ENGINE=piper)
    WhisperTranscriber ..> Transcription : returns
    KokoroSynthesizer ..> speech_text : adapts the text
    PiperSynthesizer ..> speech_text : adapts the text
    WhisperTranscriber ..> VoiceError : raises
    KokoroSynthesizer ..> VoiceError : raises
    PiperSynthesizer ..> VoiceError : raises
    VoiceError --|> Exception
    DiagnosticRunner *-- ChatSession
    DiagnosticRunner *-- ConversationManager
    DiagnosticRunner *-- "0..1" TracedLLM
    TracedLLM o-- OllamaClient : wraps

    note for KokoroSynthesizer "Kokoro and Piper have the same interface:<br/>describe() and synthesize().<br/>The web interface does not know which one it uses."
    note for DiagnosticRunner "main.py: diagnostic console.<br/>Uses the real ConversationManager<br/>and records each stage of the turn."
```

`TracedLLM` has the same methods as `OllamaClient` (`interpret()` and `generate()`), so the console's `ConversationManager` uses it without knowing it is wrapped.
