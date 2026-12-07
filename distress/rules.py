"""
@file distress/rules.py
@brief Distress patterns by level (data only).

DISTRESS_LEVELS gives the name and priority of each level.
DISTRESS_RULES are the patterns that distress.classifier uses.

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

## Display name and priority of each distress level. A higher priority means more distress.
DISTRESS_LEVELS = {
    "LOW": {
        "name": "Leve",
        "priority": 1
    },
    "MODERATE": {
        "name": "Moderado",
        "priority": 2
    },
    "SEVERE": {
        "name": "Severo",
        "priority": 3
    }
}


## Distress patterns. Each one has an id, a level and a pattern.
DISTRESS_RULES = [

    # Low level
    {
        "id": "D_LOW_001",
        "level": "LOW",
        "pattern": r"(?<!no )\bestoy nervioso\b"
    },
    {
        "id": "D_LOW_002",
        "level": "LOW",
        "pattern": r"\bestoy preocupado\b"
    },
    {
        "id": "D_LOW_003",
        "level": "LOW",
        "pattern": r"\bme siento inquieto\b"
    },
    {
        "id": "D_LOW_004",
        "level": "LOW",
        "pattern": r"\b(?:estoy|me siento) (?:estresad[oa]|agobiad[oa]|frustrad[oa]|triste|ansios[oa])\b"
    },
    {
        "id": "D_LOW_005",
        "level": "LOW",
        "pattern": r"\b(?:tengo|siento) (?:algo de |un poco de )(?:ansiedad|estres|miedo|nervios)\b"
    },

    # Moderate level
    {
        "id": "D_MOD_001",
        "level": "MODERATE",
        "pattern": r"\bestoy muy (nervioso|ansioso)\b"
    },
    {
        "id": "D_MOD_002",
        "level": "MODERATE",
        "pattern": r"\bno puedo (calmarme|tranquilizarme)\b"
    },
    {
        "id": "D_MOD_003",
        "level": "MODERATE",
        "pattern": r"\bme siento muy (nervioso|ansioso)\b"
    },
    {
        "id": "D_MOD_004",
        "level": "MODERATE",
        "pattern": r"\b(?:estoy|me siento) muy (?:estresad[oa]|agobiad[oa]|triste|angustiad[oa]|abrumad[oa]|frustrad[oa]|desbordad[oa])\b"
    },
    {
        "id": "D_MOD_005",
        "level": "MODERATE",
        "pattern": r"\b(?:tengo|siento) (?:mucha|bastante) (?:ansiedad|angustia|estres)\b"
    },
    {
        "id": "D_MOD_006",
        "level": "MODERATE",
        "pattern": r"\bno puedo dejar de (?:preocuparme|pensar|llorar)\b"
    },
    {
        "id": "D_MOD_007",
        "level": "MODERATE",
        "pattern": r"\b(?:me siento|estoy) (?:abrumad[oa]|desbordad[oa]|superad[oa])\b"
    },

    # Severe level
    {
        "id": "D_SEV_001",
        "level": "SEVERE",
        "pattern": r"\bestoy entrando en panico\b"
    },
    {
        "id": "D_SEV_002",
        "level": "SEVERE",
        "pattern": r"\bsiento panico intenso\b"
    },
    {
        "id": "D_SEV_003",
        "level": "SEVERE",
        "pattern": r"\bno puedo controlar mi panico\b"
    },
    {
        "id": "D_SEV_004",
        "level": "SEVERE",
        "pattern": r"\b(?:tengo|estoy teniendo|me esta dando|me dio) (?:un )?ataque de panico\b"
    },
    {
        "id": "D_SEV_005",
        "level": "SEVERE",
        "pattern": r"\b(?:me siento (?:completamente desbordad[oa]|fuera de control)|estoy fuera de control)\b"
    }
]
