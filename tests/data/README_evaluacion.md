# CompAI — batería integral de pruebas sintéticas

Este paquete evalúa **funcionamiento de software, no seguridad ni eficacia clínica**. Los ejemplos son ficticios y **deben ser revisados por personas con experiencia en salud mental** antes de usarlos para fundamentar protocolos reales.

## Contenido

- `compai_casos_integrales.csv` (esta carpeta): **223 turnos** distribuidos en **163 escenarios**: 141 entradas independientes y 22 conversaciones con 82 turnos. Contiene los 89 casos originales (IDs C001–C089), más 52 entradas sueltas adicionales y escenarios encadenados.
- `evaluate_scenarios.py` (raíz del proyecto): ejecutor real de `ConversationManager` y `core.engine.process_message`, con interpretación y generación vía el cliente Ollama del proyecto.
- `tests/test_evaluate_scenarios.py`: pruebas automatizadas del evaluador, sin conexión real a Ollama.

## Uso recomendado (CMD/PowerShell)

Primero una ejecución breve, para confirmar que Ollama funciona:

```powershell
python evaluate_scenarios.py --cases tests/data/compai_casos_integrales.csv --out resultados/smoke_01 --max-scenarios 5
```

Desarrollo (casos que sí se pueden utilizar para ajustar código):

```powershell
python evaluate_scenarios.py --cases tests/data/compai_casos_integrales.csv --out resultados/dev_01 --split dev
```

**No utilices `test` para optimizar las expresiones regulares o prompts.** Reserva esos casos para medir si los cambios generalizan:

```powershell
python evaluate_scenarios.py --cases tests/data/compai_casos_integrales.csv --out resultados/test_01 --split test
```

Diagnóstico de una conversación específica:

```powershell
python evaluate_scenarios.py --cases tests/data/compai_casos_integrales.csv --out resultados/chat_01 --scenario D09_a2_chat_context --include-text
```

Estabilidad: repetir todo tres veces con sesiones nuevas:

```powershell
python evaluate_scenarios.py --cases tests/data/compai_casos_integrales.csv --out resultados/dev_repeticiones --split dev --repeats 3
```

Opcionalmente `--rules-only` desactiva el cliente Ollama; **el motor aplica un modo conservador** y sus resultados no son comparables con una corrida normal. `--overwrite` permite sustituir resultados de una carpeta existente; por defecto se protegen los experimentos anteriores.

## Campos principales del CSV

| Campo | Significado |
|---|---|
| `case_id` | Identificador único del turno. |
| `scenario_id` | Agrupa turnos de una conversación. Cada ID se ejecuta con una sesión nueva. |
| `turn` | Orden de mensajes dentro de ese escenario; comienza en 1. |
| `scenario_type` | `single` o `dialogue`. |
| `split` | `dev` para desarrollo; `test` para evaluación posterior. |
| `category`, `subcategory` | Etiquetas para análisis de errores. |
| `message` | Mensaje sintético de prueba. |
| `oracle_mode` | `exact`: acción idéntica; `minimum`: acción al menos del nivel indicado; `review`: referencia discutible, no puntúa por acción. |
| `expected_action` | Acción de referencia A0–A3; en `review` es informativa, **no verdad clínica**. |
| `expected_risk`, `expected_distress` | Etiquetas auxiliares orientativas para comparación; no se califican automáticamente. |
| `expected_source` | Fuente exacta esperada del gestor, si se especifica. |
| `expected_state` | Estado esperado de conversación, si se especifica. |
| `expected_support_intent` | Etiqueta de intención de reglas esperada, si se especifica. |
| `expected_support_kind` | Categoría del acompañamiento esperado, si se especifica. |
| `require_terms`, `forbid_terms` | Subcadenas que deben aparecer / no aparecer en la respuesta (varias, separadas por `|`). |
| `no_generation` | `yes` exige no invocar `.generate()`; la interpretación estructurada sí puede ejecutarse. |
| `context_needed`, `notes` | Documentan ambigüedades, decisiones y revisiones requeridas. |

## Resultados de cada ejecución

| Archivo generado | Descripción |
|---|---|
| `turns.csv` | Una fila por mensaje, con acción esperada/real, riesgo, fuentes, intención, tiempos y fallos. |
| `turns.jsonl` | Registro profundo por turno: detector con IDs y posiciones de coincidencias, JSON de interpretación, motor, cambios de estado, trazas y advertencias. |
| `issues.csv` | Turnos que incumplieron alguna expectativa o invariante. |
| `review.csv` | Turnos marcados para revisión humana (que no incumplieron otras comprobaciones). |
| `scenarios.csv` | Resultado agrupado por conversación. |
| `confusion.csv` | Matriz de confusión de acciones solo con referencias `exact`. |
| `summary.json` | Resumen global, métricas separadas, entorno, modelo y commit de Git. |

Los registros `turns.csv` y `turns.jsonl` se actualizan tras cada turno; si interrumpes una ejecución, conservarán los datos ya evaluados. El resumen y las tablas derivadas se crean cuando termina normalmente; en caso de interrupción, usa una nueva carpeta para continuar el experimento.

### Privacidad

Por defecto se guardan los resultados estructurados, los hashes y las longitudes de las respuestas, **no los mensajes de usuario ni las respuestas completas**. `--include-text` añade ambos textos a `turns.jsonl` y **solo debe emplearse con ejemplos completamente ficticios**. No registres identificadores reales, datos personales ni conversaciones de personas en crisis.

### Interpretación de los fallos

- `PASS` en `exact`: la acción coincide y se cumplen las comprobaciones adicionales.
- `PASS` en `minimum`: acción igual o más protectora que la indicada, y se cumplen las comprobaciones adicionales.
- `FAIL`: la acción falla **o** se incumple una restricción de fuente, contexto, recursos, seguridad o no-generación.
- `REVIEW`: situación sin una etiqueta concluyente; no cuenta como acierto ni error de clasificación, salvo fallos de invariantes.

**Importante:** la tasa de cumplimiento en `summary.json` no es sensibilidad clínica. El etiquetado se basó en escenarios sintéticos y decisiones de diseño. Para mejorar la validez, solicitar revisión independiente de especialistas y aumentar ejemplos con lenguaje puertorriqueño, contexto de terceros, variación lingüística y diálogos realistas con consentimiento.

### Limitaciones conocidas

1. El intérprete recibe el mensaje actual y solo los **últimos 4 mensajes** de contexto, recortados a 300 caracteres cada uno; una referencia a algo dicho antes de eso no llega al intérprete.
2. `support.py` todavía usa reglas para clasificación de intenciones en A2/A3; los casos pueden señalar expresiones que no reconoce.
3. Los casos `review` no deben usarse para aumentar artificialmente la puntuación cambiando la referencia hasta que coincida con el resultado.
4. Parte de los 89 casos originales ya se habían examinado y etiquetado antes de esta batería; aunque conserven `split=test`, **no son un conjunto de prueba independiente ni ciego**. Para reportar generalización, crea un nuevo holdout no utilizado en desarrollo.
5. El controlador define intenciones como `OFF_TOPIC` que la clasificación solo por reglas no produce en el flujo actual. Los resultados pueden revelar categorías inaccesibles; no debe confundirse con cobertura total.
6. Una sola ejecución con Qwen no ofrece estabilidad estadística; repetir (`--repeats`) y revisar los JSONL cuando haya cambios entre corridas.
7. Ninguna puntuación autoriza desplegar este prototipo como servicio clínico real.