"""
@file techniques/catalog.py
@brief Catalog of regulation techniques (data only).

Each technique has its steps, the distress levels it fits, the source
that supports it and a caution note: it is not a diagnosis or therapy.
keywords are the (normalized) words the person can use to pick the
technique by name in the exercise menu.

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

## Regulation techniques by id. Each one has: id, name, keywords, levels,
## description, steps, source and caution.
TECHNIQUES = {

    "AFFECT_LABELING": {
        "id": "AFFECT_LABELING",
        "name": "Etiquetado emocional",
        "keywords": ["etiquetado", "etiquetar", "emocion", "emociones"],
        "levels": ["LOW"],
        "description": (
            "Ejercicio breve para identificar y "
            "nombrar emociones."
        ),
        "steps": [
            "Si te parece bien, intenta identificar "
            "qué emoción estás sintiendo.",

            "Ponle un nombre a esa emoción, por "
            "ejemplo: preocupación, miedo o tensión.",

            "Si deseas, describe con tus propias "
            "palabras qué está provocando esa emoción."
        ],
        "source": (
            "Lieberman et al. (2007), "
            "doi:10.1111/j.1467-9280.2007.01916.x"
        ),
        "caution": (
            "Es una actividad de identificación "
            "emocional, no un diagnóstico ni terapia."
        )
    },

    "SLOW_BREATHING": {
        "id": "SLOW_BREATHING",
        "name": "Respiración lenta",
        "keywords": ["respiracion", "respirar", "respira"],
        "levels": ["MODERATE", "SEVERE"],
        "description": (
            "Ejercicio de respiración suave y "
            "sin retenciones prolongadas."
        ),
        "steps": [
            "Siéntate cómodamente, si puedes. "
            "No necesitas forzar tu respiración.",

            "Permite que el aire entre suavemente "
            "por la nariz, si te resulta cómodo.",

            "Deja salir el aire lentamente, "
            "sin aguantar la respiración.",

            "Continúa a un ritmo cómodo. "
            "Puedes detenerte si te incomoda."
        ],
        "source": (
            "NHS - Breathing exercises for stress"
        ),
        "caution": (
            "No forzar la respiración ni utilizar "
            "retenciones prolongadas. Si aparece "
            "malestar físico, detener el ejercicio."
        )
    },

    "MUSCLE_RELAXATION": {
        "id": "MUSCLE_RELAXATION",
        "name": "Relajación muscular abreviada",
        "keywords": ["relajacion", "muscular", "musculos", "relajar"],
        "levels": ["MODERATE"],
        "description": (
            "Ejercicio breve para reconocer y "
            "liberar tensión muscular."
        ),
        "steps": [
            "Busca una posición cómoda. "
            "Puedes omitir cualquier movimiento "
            "que resulte incómodo.",

            "Aprieta suavemente una mano durante "
            "unos cinco segundos, sin causar dolor.",

            "Suelta la mano y observa la diferencia "
            "entre tensión y relajación.",

            "Si te resulta cómodo, repite el "
            "proceso con la otra mano."
        ],
        "source": (
            "Blackpool Teaching Hospitals NHS - "
            "A Self Help Guide to Manage Anxiety"
        ),
        "caution": (
            "No tensar músculos lesionados o "
            "dolorosos. Detener ante molestias."
        )
    },

    "GROUNDING_54321": {
        "id": "GROUNDING_54321",
        "name": "Grounding 5-4-3-2-1",
        "keywords": ["grounding", "54321", "5-4-3-2-1", "5 4 3 2 1", "sentidos"],
        "levels": ["SEVERE"],
        "description": (
            "Ejercicio de orientación sensorial "
            "hacia el entorno presente."
        ),
        "steps": [
            "Si te parece bien, observa el lugar "
            "donde estás. Identifica cinco cosas "
            "que puedas ver.",

            "Ahora identifica cuatro cosas "
            "que puedas sentir mediante el tacto.",

            "Presta atención a tres sonidos "
            "que puedas escuchar.",

            "Identifica dos olores que percibas. "
            "Si no hay ninguno, puedes omitirlos.",

            "Identifica un sabor que percibas "
            "o recuerda un sabor familiar."
        ],
        "source": (
            "NHS Inform - Grounding exercises"
        ),
        "caution": (
            "Se puede omitir cualquier paso "
            "que resulte incómodo o impracticable."
        )
    }
}
