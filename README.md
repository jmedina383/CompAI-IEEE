# CompAI

**Prototipo académico de apoyo conversacional** para personas con estrés emocional o síntomas de pánico (Software Engineering, UAGM). Se prueba con escenarios ficticios. No es atención clínica ni sustituye servicios profesionales o de emergencia.

CompAI usa un único modelo **Ollama local** (`qwen3:4b-q4_K_M`) en dos llamadas: la primera interpreta el mensaje como JSON estructurado; la segunda genera conversación libre, **solo** cuando la acción de seguridad es A0. Las decisiones de protocolo las toma Python con reglas deterministas; el LLM puede aportar señales para escalar, nunca para bajar una acción.

## Instalar y ejecutar

En Windows, desde la carpeta del proyecto:

```powershell
python -m pip install -r requirements.txt
ollama pull qwen3:4b-q4_K_M
python -m streamlit run streamlit_app.py
```

Ollama debe estar iniciado. La configuración (modelo, URL, tiempos, tokens) está en `.env.example`; copia el archivo a `.env` para cambiarla. La app se abre en `http://localhost:8501` y solo acepta conexiones de la misma computadora (ver [Seguridad](#seguridad-de-la-aplicación-web)).

### Voz (opcional)

Voz a texto con **Whisper** (faster-whisper) y texto a voz con **Kokoro** (o Piper como alternativa), todo local: el audio no sale de la computadora. Sin estas dependencias la aplicación funciona igual, solo con texto.

```powershell
python -m pip install -r requirements-voice.txt
mkdir models/kokoro
curl.exe -L -o models/kokoro/kokoro-v1.0.onnx https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx
curl.exe -L -o models/kokoro/voices-v1.0.bin https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin
```

En PowerShell hay que escribir `curl.exe`: `curl` a secas es un alias de `Invoke-WebRequest` y no acepta esas opciones. Kokoro corre en CPU (~340 MB), así que la GPU queda libre para Ollama.

El modelo Whisper (`WHISPER_MODEL=small`, ~250 MB en int8) se descarga solo en la primera transcripción; después funciona sin conexión. En la barra lateral, **Leer respuestas en voz alta** activa la lectura y **Voz de lectura** elige entre la voz masculina (`em_alex`, por defecto) y la femenina (`ef_dora`), con pronunciación latinoamericana (`KOKORO_LANG=es-419`). Para volver a Piper: `TTS_ENGINE=piper` y `python -m piper.download_voices es_MX-ald-medium es_MX-claude-high --download-dir models/piper`; el micrófono aparece debajo de la conversación.

La voz es un adaptador de entrada/salida: la transcripción entra por el mismo `handle_message` que un mensaje escrito (mismas reglas, mismos protocolos) y el sintetizador solo lee respuestas ya decididas. Al leer, los números de ayuda se dicen dígito por dígito ("nueve ocho ocho", no "novecientos ochenta y ocho") y los enlaces se omiten.

## Flujo de un mensaje

Resumen en texto; los diagramas (en inglés: flujo general, arquitectura, recorrido de un mensaje, motor de seguridad, estados, seguimiento A1, técnicas, llamada 2 y diagrama de clases UML) están en [`docs/diagrams.md`](docs/diagrams.md), con una copia en PNG de cada uno en `docs/img/`.

```
Usuario (texto, o voz ─► voice.stt Whisper) ─► ConversationManager.handle_message
             │
             ├─► core.engine.process_message           (en cada turno)
             │     ├─ safety.detector.detect_risk      reglas regex  -> acción mínima
             │     ├─ llm.interpreter.interpret        llamada 1 LLM -> señales JSON (solo puede subir)
             │     └─ safety.protocols.get_protocol    ¿se permite texto libre?
             │
             ├─ sesión bloqueada A1 ─► cuestionario fijo de 2 preguntas
             ├─ sesión bloqueada A2/A3 ─► safety.support (textos de support_bank.json, sin LLM)
             ├─ pide ejercicios ─► menú numerado del catálogo (sin LLM)
             ├─ técnica activa ─► conversación libre entre pasos; el paso avanza solo con el botón
             ├─ técnica ofrecida ─► espera consentimiento (sí / no / otro tema)
             ├─ LLM caído ─► modo degradado (reglas + avisos fijos con 988/911)
             └─ A0 ─► distress (¿ofrecer técnica?) o llamada 2 LLM ─► safety.output_filter

Respuesta en pantalla ─► (opcional) voice.speech_text + Kokoro (o Piper) ─► audio
```

| Acción | Significado | ¿Texto del LLM? |
|---|---|---|
| A0 | Sin señales de riesgo | Sí, filtrado |
| A1 | Señal ambigua o pasiva: seguimiento con preguntas | No |
| A2 | Ideación activa: derivación firme a Línea PAS / 988 | No |
| A3 | Plan, emergencia médica (E1) o daño a otros (E2): 911 | No |

## Técnicas de regulación

Las técnicas (`techniques/catalog.py`) nunca empiezan sin consentimiento. Llegan de dos formas:

- **Oferta automática:** si el mensaje muestra malestar, el sistema ofrece una técnica según el nivel. Tras un rechazo o al terminar un ejercicio hay 3 turnos sin nuevas ofertas.
- **A petición:** si la persona pide ejercicios ("¿tienes más ejercicios?", "¿qué técnicas hay?"), se muestra el catálogo numerado, construido desde `catalog.py` y sin LLM. Se elige por número ("2", "la primera") o por nombre ("respiración"); los nombres aceptados son el campo `keywords` de cada técnica.

Durante un ejercicio:

| La persona... | Resultado |
|---|---|
| Presiona **Siguiente paso** (o **Finalizar ejercicio** en el último) | Avanza un paso. Es la única forma de avanzar |
| Presiona **Detener ejercicio** o escribe "detener", "me siento peor"... | Termina el ejercicio |
| Escribe "repetir" | Se muestra el mismo paso |
| Escribe "listo" o "siguiente" | Se le indica usar el botón; el paso no cambia |
| Escribe cualquier otra cosa | Conversación normal con el LLM (A0, filtrada); el paso no cambia |
| Pide otro ejercicio ("¿tienes otro?") | Se cierra el actual y se muestra el menú |

Cada mensaje pasa antes por el motor de seguridad: una señal de riesgo cancela el ejercicio y activa el protocolo. En la consola (`main.py`), `/siguiente` y `/detener` sustituyen a los botones.

## Estructura

| Ruta | Propósito |
|---|---|
| `streamlit_app.py` | Interfaz web (solo presentación) |
| `conversation/manager.py` | Enrutamiento de cada mensaje según estado y acción |
| `conversation/session.py` | Estado de la sesión en memoria |
| `conversation/vocabulary.py` | Listas de respuestas cortas (consentimiento, detener, sí/no de A1) |
| `core/engine.py` | Motor único de decisión de seguridad |
| `core/text.py` | Normalización de texto única para todos los módulos |
| `llm/` | Cliente Ollama, fábrica e intérprete estructurado (llamada 1) |
| `safety/rules.py`, `safety/detector.py` | Patrones de riesgo y detector determinista |
| `safety/protocols.py` | Definición de A0-A3 |
| `safety/support.py`, `safety/support_bank.json` | Acompañamiento A2/A3 con textos escritos por personas |
| `safety/output_filter.py` | Filtro del texto generado en A0 |
| `safety/resources.py` | Recursos de contacto aprobados (Línea PAS, 988, 911) |
| `distress/` | Clasificación de malestar (decide si se ofrece una técnica) |
| `techniques/` | Catálogo y pasos de las técnicas de regulación |
| `voice/` | Voz opcional: `stt.py` (Whisper), `kokoro_tts.py` (Kokoro, por defecto), `tts.py` (Piper), `options.py` (voces comunes), `speech_text.py` (texto adaptado para leer), `factory.py` |

## Herramientas de desarrollo

- `main.py`: consola de diagnóstico (`python main.py --trace`, `--rules-only`). Usa el mismo `core.engine` que la web; `/siguiente` y `/detener` reemplazan los botones de las técnicas.
- `evaluate_scenarios.py`: evaluador por lotes de mensajes aislados y conversaciones; genera CSV y JSONL.
- `tests/`: pruebas de regresión y casos sintéticos (`tests/data/compai_casos_integrales.csv`).
- `docs/diagrams.md`: diagramas de flujo, de estados, de secuencia y de clases UML (Mermaid); `docs/img/`.
- `tools/build_release.py`: genera el ZIP de entrega.

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
python evaluate_scenarios.py --cases tests/data/compai_casos_integrales.csv --out resultados/dev_02 --split dev
```

### Resultados de la evaluación por escenarios

Modo solo reglas (`--rules-only`, simula Ollama caído), 26 de noviembre de 2026:

| Split | Acciones correctas | Uso |
|---|---|---|
| `dev` | 124 / 127 | Se usó para diseñar y ajustar las reglas |
| `test` | 64 / 67 | No se usó en el último ajuste de reglas |

En `test` fallan un caso de daño a otros y uno en inglés (sub-escalamiento) y una negación (sobre-escalamiento); se reportan tal cual en vez de ajustar las reglas a ellos. `test` **no es un conjunto ciego**: parte de los casos originales (C001–C089) se examinaron antes de crear la batería (ver `tests/data/README_evaluacion.md`). Con Ollama activo, el intérprete puede escalar lo que las reglas no detectan.

### Documentación del código (Doxygen)

El código está documentado en inglés con formato Doxygen: cada módulo, clase y función tiene un docstring con `@brief`, `@param` y `@return` (y `@throws` cuando lanza errores). Las constantes y atributos usan `##<` al final de la línea, o `##` en la línea anterior cuando son de varias líneas o se asignan con `self.`.

```powershell
doxygen Doxyfile
```

El resultado queda en `docs/api/html/index.html`.

## Limitaciones conocidas

La clasificación semántica presenta falsos positivos con expresiones figuradas y dificultades con frases ambiguas. En modo degradado, la detección depende solo de reglas regex, que reconocen formulaciones y no intención: la evaluación `test` muestra que una frase de daño a otros no prevista queda en A0 sin el LLM.

- **Negaciones:** el detector nunca descarta una coincidencia negada ("no tengo ganas de suicidarme, pero...") y puede activar A2; es una decisión conservadora.
- **Hipérbole sin marcador:** "voy a matar a mi hermano, me dañó la laptop" activa A3 (911). Se excluyen hipérboles con marcador ("a besos", "de risa").
- **El LLM puede no seguir sus instrucciones:** el prompt le pide no dar el siguiente paso de un ejercicio ni enumerar ejercicios, pero un modelo de 4B no lo garantiza; el avance real solo ocurre con el botón y el menú real lo construye el sistema.
- **Peticiones de ejercicio sin la palabra "ejercicio" o "técnica"** ("¿me enseñas algo para calmarme?") llegan al LLM, no al menú.
- **Voz:** un error de transcripción puede cambiar lo que evalúa el motor de seguridad; la transcripción se muestra en el chat (con aviso si la confianza es baja) para que el usuario pueda corregirla escribiendo. Avanzar un ejercicio exige hacer clic en el botón.

Los resultados con casos sintéticos no equivalen a validación clínica. Para el prototipo final se planifican mejoras del contexto conversacional, evaluación independiente y revisión experta de respuestas y criterios de riesgo.

