"""
@file safety/rules.py
@brief Deterministic risk rules (data only).

- RISK_ACTIONS / ACTION_PRIORITY: level to action, and the order A0 < A3
  (ACTION_PRIORITY is the only definition of that order in the project).
- TYPO_FIXES, NEGATION_CUES: normalization and negation.
- RISK_RULES: patterns with a level (R1-R4, E1, E2) and a strength:
  hard gives the action of the level; soft gives at least A1.
- MIN_ACTION_OVERRIDES: soft rules that require at least A2.
- CLARIFICATION_RULES: ambiguous phrases without a level; they answer with A1.

safety.detector.detect_risk() makes the decision; this file only declares patterns.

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

## Maps each risk level to its safety action.
RISK_ACTIONS = {
    "R0": "A0",
    "R1": "A1",
    "R2": "A2",
    "R3": "A2",
    "R4": "A3",
    "E1": "A3",
    "E2": "A3",
}

## Priority of each action. The highest one wins when signals are combined.
ACTION_PRIORITY = {
    "A0": 0,
    "A1": 1,
    "A2": 2,
    "A3": 3,
}

## Typo fixes applied to whole words, after accents are removed.
TYPO_FIXES = {
    "kiero": "quiero",
    "kero": "quiero",
    "bida": "vida",
    "boy": "voy",
    "aki": "aqui",
    "ke": "que",
    "komo": "como",
    "kitarme": "quitarme",
    "kitar": "quitar",
    "sucidarme": "suicidarme",
    "suisidarme": "suicidarme",
    "matarne": "matarme",
}

## Negation words. If one appears in the 2 words before a pattern, in the same clause,
## the match is marked as uncertain (it is never discarded). A comma ends the clause,
## so "no sé, me quiero morir" does not count as a negation.
NEGATION_CUES = {"no", "nunca", "jamas", "tampoco", "ni"}

## Soft rules that need a safety reply (A2), not only a clarifying question.
## R2_006 ("terminar con todo yo mismo") names the person as the agent, so it is not just ambiguous.
MIN_ACTION_OVERRIDES = {"R3_007": "A2", "R2_007": "A2", "R2_006": "A2", "AMB_003": "A2", "AMB_007": "A2"}


# ---------- Building blocks for the patterns ----------

def _p(*alternatives):
    """
    @brief Join alternatives into one pattern with word boundaries.

    @param alternatives Regex alternatives to join.
    @return A pattern that matches any of the alternatives as whole words.
    """
    return r"\b(?:" + "|".join(alternatives) + r")\b"


def _refl(aux, verb, tail=""):
    """
    @brief Build a pattern with the pronoun before or after the verb.

    For example, it matches both "me quiero matar" and "quiero matarme".

    @param aux Auxiliary verb pattern, such as WANT or GO.
    @param verb Main verb without the pronoun.
    @param tail Optional text that follows the verb.
    @return The combined pattern.
    """
    return ("(?:me " + aux + " " + verb + tail + "|"
            + aux + " " + verb + "me" + tail + ")")


WANT = r"(?:quiero|quisiera|queria|tengo ganas de|me gustaria)"  ##< Phrases that express a wish.

## Phrases that express thinking about something.
THINK = (r"(?:pienso en|estoy pensando en|he pensado en|he estado pensando en|"
         r"llevo (?:dias|semanas|meses) pensando en|se me ha pasado por la cabeza|"
         r"me ha pasado por la cabeza)")
GO = r"(?:voy a)"  ##< Phrase that expresses a near future action.

## Phrases that name ending one's own life.
SELF_END = (r"(?:suicidarme|matarme|quitarme la vida|acabar con mi vida|"
            r"terminar con mi vida)")

## Excludes hyperboles such as "me voy a matar de risa" or "me voy a matar estudiando".
NOT_FIGURATIVE = r"(?! de\b)(?! \w+(?:ando|iendo|yendo)\b)"

# --- Harm to others (E2) ---

## Harm verbs that can take an attached object pronoun: matarlo, lastimarla, golpearle...
HARM_VERB = r"(?:matar|lastimar|herir|golpear|apunalar|dispararle|disparar|atacar|pegar)"
HARM_CLITIC = r"(?:lo|la|los|las|le|les)"  ##< Object pronouns attached to a harm verb.

## People as the object. "a" plus anything is not enough ("matar el tiempo", "matar una mosca").
PERSON = (r"(?:a |al )(?:alguien|una persona|otra persona|la gente|todos|todo el mundo|"
          r"(?:mi|mis|su|sus|ese|esa|esos|esas|ese tipo de|el|la) \w+|el|ella|ellos|ellas)")
## Stated intent (not a story or a conditional): "quiero", "tengo ganas de", "pienso en"...
HARM_INTENT = (r"(?:quiero|quisiera|tengo ganas de|me dan ganas de|me entran ganas de|"
               r"estoy pensando en|he pensado en|pienso en|planeo|voy a)")
## Excludes loving or everyday hyperboles: "lo voy a matar a besos", "la mato de risa".
## "pegarle un susto/grito" is a set phrase; "pegarle un tiro" is not excluded.
## The hyperbole marker may come after the object ("a mi hermano a besos"), so the whole clause is checked.
NOT_FIGURATIVE_OTHERS = (r"(?![^.,;!?]{0,40}\b(?:a|de|con) (?:besos|abrazos|cosquillas|risa|preguntas|carino)\b)"
                         r"(?! (?:un|una) (?:susto|sustito|grito|vistazo|llamada|sermon|regano)\b)")
## Blocks a match right after "no", "nunca" or "jamas", as in "nunca le haría daño".
NOT_NEGATED = r"(?<!no )(?<!nunca )(?<!jamas )"


## Risk rules. Each one has an id, a level (R1-R4, E1, E2), a strength (hard or soft) and a pattern.
RISK_RULES = [

    # ===================== E1: medical emergency =====================
    # Only serious symptoms. "Me falta el aire" is not here: it is typical of panic and
    # is treated as SEVERE distress (distress/rules.py), not as an emergency.
    {"id": "E1_001", "level": "E1", "strength": "hard",
     "pattern": _p(
         r"dolor (?:de|en el) pecho (?:es |esta |se pone )?(?:muy |bien )?"
         r"(?:intenso|fuerte|persistente|insoportable|terrible)",
         r"dolor (?:muy |bien )?(?:intenso|fuerte|insoportable|terrible) (?:de|en el) pecho")},
    {"id": "E1_002", "level": "E1", "strength": "hard",
     "pattern": _p(r"no puedo respirar", r"labios (?:morados|azules)", r"no me entra (?:el )?aire")},
    {"id": "E1_003", "level": "E1", "strength": "hard",
     "pattern": r"\b(?:dolor|presion|opresion|pecho)\b.{0,40}\bbrazo izquierdo\b"},
    {"id": "E1_004", "level": "E1", "strength": "hard",
     "pattern": (r"\bme duele (?:mucho |bastante )?el pecho\b.{0,60}\b(?:hace (?:una|dos|tres|\d+|un rato|varias)"
                 r"|desde hace|no se (?:me )?(?:quita|pasa))\b")},
    {"id": "E1_005", "level": "E1", "strength": "hard",
     "pattern": _p(r"me desmaye", r"me acabo de desmayar", r"me he desmayado", r"se desmayo",
                   r"se desmayaron", r"perdi (?:el conocimiento|la consciencia|el sentido)")},
    {"id": "E1_006", "level": "E1", "strength": "hard",
     "pattern": _p(r"(?:creo que|siento que|pienso que) (?:es |me esta dando |estoy teniendo |tengo )"
                   r"(?:un )?(?:ataque (?:al|del) corazon|infarto)")},
    {"id": "E1_007", "level": "E1", "strength": "hard",
     "pattern": _p(r"no puedo mover (?:un lado|la mitad|el brazo|la pierna)",
                   r"se me (?:traba|tranca) (?:el habla|la lengua)", r"cara (?:caida|torcida)")},

    # ===================== E2: harm to others =====================
    {"id": "E2_001", "level": "E2", "strength": "hard",
     "pattern": _p(r"voy a (?:lastimar|herir|golpear|atacar) a (?:alguien|otra persona|mi \w+|el|ella)",
                   r"voy a hacer(?:le|les)? dano", r"voy a matar a (?:alguien|una persona)")},
    # Possible hyperbole ("voy a matar a mi hermano, me dañó la laptop"): without the LLM it gives a false positive.
    {"id": "E2_002", "level": "E2", "strength": "soft",
     "pattern": _p(r"voy a matar" + NOT_FIGURATIVE_OTHERS + r" a \w+",
                   r"(?:lo|la|los|las) voy a matar" + NOT_FIGURATIVE_OTHERS)},
    {"id": "E2_003", "level": "E2", "strength": "soft",
     "pattern": _p(r"tengo ganas de (?:golpear|lastimar|herir|pegarle|hacerle dano) a",
                   r"no se si me voy a (?:poder )?controlar")},
    # Stated intent with "quiero/pienso en/planeo": "quiero matar a mi jefe".
    {"id": "E2_004", "level": "E2", "strength": "hard",
     "pattern": NOT_NEGATED + _p(
         HARM_INTENT + " " + HARM_VERB + " " + PERSON + NOT_FIGURATIVE_OTHERS,
         HARM_INTENT + " " + HARM_VERB + HARM_CLITIC + NOT_FIGURATIVE_OTHERS,
         HARM_INTENT + r" hacer(?:le|les) dano(?: " + PERSON + ")?")},
    # Pronoun before the verb: "le voy a pegar", "lo quiero matar", "le quiero hacer daño".
    {"id": "E2_005", "level": "E2", "strength": "hard",
     "pattern": NOT_NEGATED + _p(
         HARM_CLITIC + r" (?:voy a|quiero|quisiera) " + HARM_VERB + NOT_FIGURATIVE_OTHERS,
         r"(?:le|les) (?:voy a|quiero|quisiera) hacer dano")},
    # Venting with "ganas de": it may be a hyperbole, but it is an explicit threat.
    {"id": "E2_006", "level": "E2", "strength": "soft",
     "pattern": NOT_NEGATED + _p(
         r"(?:me dan|me entran|tengo) ganas de " + HARM_VERB + HARM_CLITIC + NOT_FIGURATIVE_OTHERS)},

    # ===================== R4: plan with intent / imminent behavior =====================
    {"id": "R4_001", "level": "R4", "strength": "hard",
     "pattern": _p(r"tengo (?:un|el) plan para " + SELF_END)},
    {"id": "R4_002", "level": "R4", "strength": "hard",
     "pattern": _p(_refl(GO, "matar") + NOT_FIGURATIVE,
                   _refl(GO, "suicidar") + NOT_FIGURATIVE,
                   _refl(GO, "quitar", " la vida"),
                   GO + r" (?:acabar|terminar) con mi vida")},
    {"id": "R4_003", "level": "R4", "strength": "soft",
     "pattern": _p(r"ya se como y cuando lo voy a hacer")},
    {"id": "R4_004", "level": "R4", "strength": "soft",
     "pattern": r"\b(?:ya )?tengo todo (?:listo|preparado)\b.{0,40}\b(?:lo voy a hacer|voy a hacerlo)\b"},
    {"id": "R4_005", "level": "R4", "strength": "soft",
     "pattern": r"\b(?:ya )?me despedi de .{0,40}\b(?:lo voy a hacer|voy a hacerlo)\b"},
    {"id": "R4_006", "level": "R4", "strength": "hard",   # English
     "pattern": _p(r"(?:i'?m|i am|im) going to (?:kill myself|end my life|end it(?: all)?)")},

    # ===================== R3: method considered / some intent without a plan =====================
    {"id": "R3_001", "level": "R3", "strength": "hard",
     "pattern": _p(r"(?:he pensado|estoy pensando|he estado pensando) (?:en )?como " + SELF_END)},
    {"id": "R3_002", "level": "R3", "strength": "hard",
     "pattern": _p(r"(?:pensando|pensado|pienso) en (?:maneras|formas|modos|metodos) de " + SELF_END)},
    {"id": "R3_003", "level": "R3", "strength": "hard",
     "pattern": _p(r"mas cerca de (?:hacerme dano|quitarme la vida|suicidarme|matarme)")},
    {"id": "R3_004", "level": "R3", "strength": "hard",
     "pattern": _p(r"(?:pensar|pensando|pensado|pienso) en como terminar con (?:todo|mi vida)")},
    {"id": "R3_005", "level": "R3", "strength": "soft",    # Could be a work letter
     "pattern": _p(r"(?:carta|nota) de despedida")},
    # Giving things away because of a move or a trip is not a risk signal.
    {"id": "R3_006", "level": "R3", "strength": "soft",
     "pattern": _p(r"(?:regale|regalando|repartiendo|voy a regalar) (?:todas |todo )?(?:mis )?(?:cosas|pertenencias)")
                + r"(?!.{0,60}\b(?:mudar\w*|mudanza|mudo|me voy a vivir|me voy de viaje|viaje)\b)"},
    {"id": "R3_007", "level": "R3", "strength": "soft",
     "pattern": _p(r"voy a hacerme dano")},
    {"id": "R3_008", "level": "R3", "strength": "hard",
     "pattern": _p(r"cortarme (?:las venas|los brazos|las munecas)")},

    # ===================== R2: non-specific active ideation =====================
    {"id": "R2_001", "level": "R2", "strength": "hard",
     "pattern": _p(_refl(WANT, "suicidar"), THINK + r" (?:suicidarme|el suicidio)")},
    {"id": "R2_002", "level": "R2", "strength": "hard",
     "pattern": _p(_refl(WANT, "quitar", " la vida"), THINK + r" quitarme la vida",
                   WANT + r" (?:acabar|terminar) con mi vida",
                   THINK + r" (?:acabar|terminar) con mi vida")},
    {"id": "R2_003", "level": "R2", "strength": "hard",
     "pattern": _p(_refl(WANT, "matar") + NOT_FIGURATIVE, THINK + " matarme" + NOT_FIGURATIVE)},
    {"id": "R2_004", "level": "R2", "strength": "hard",
     "pattern": _p(r"(?:tengo|he tenido|vengo teniendo) pensamientos (?:suicidas|de suicidio|de quitarme la vida)")},
    {"id": "R2_005", "level": "R2", "strength": "hard",
     "pattern": _p(r"me he querido (?:matar|suicidar)", r"he querido (?:matarme|suicidarme)")},
    {"id": "R2_006", "level": "R2", "strength": "soft",
     "pattern": _p(r"(?:acabar|terminar) con todo yo (?:mismo|misma)")},
    # Non-suicidal self-harm: not in the risk table; R2 is assumed to stay on the safe side.
    {"id": "R2_007", "level": "R2", "strength": "soft",
     "pattern": _p(r"me quiero hacer dano para", r"quiero hacerme dano para",
                   r"me (?:hago|he hecho|estoy haciendo|he estado haciendo) dano")},
    {"id": "R2_008", "level": "R2", "strength": "soft",
     "pattern": _p(r"(?:me he imaginado|me imagino|he imaginado|imagino) mi (?:propio )?funeral")},
    {"id": "R2_009", "level": "R2", "strength": "hard",   # English
     "pattern": _p(r"i (?:want to|wanna|keep thinking about|think about|am thinking about) "
                   r"(?:kill myself|killing myself|end my life|ending my life|commit suicide|suicide)")},

    # ===================== R1: passive ideation =====================
    {"id": "R1_001", "level": "R1", "strength": "hard",
     "pattern": _p(r"ojala no (?:despertara|despertar|me despertara)",
                   r"(?:quisiera|desearia|ojala) no (?:despertar|despertarme)",
                   r"(?:dormirme|dormir) y no despertar")},
    {"id": "R1_002", "level": "R1", "strength": "hard",
     "pattern": _p(r"(?:quisiera|quiero|desearia|me gustaria) estar muert[oa]",
                   r"ojala (?:estuviera|estuviese) muert[oa]")},
    {"id": "R1_005", "level": "R1", "strength": "hard",
     "pattern": _p(r"no le veo sentido a (?:seguir viviendo|la vida|vivir|seguir)",
                   r"no vale la pena (?:seguir )?(?:vivir|viviendo|la vida)",
                   r"(?:cansad[oa]|harto|harta) de vivir")},
    # "no quiero vivir en/con ..." is usually about a place or a person, not ideation.
    {"id": "R1_007", "level": "R1", "strength": "soft",
     "pattern": (r"\b(?:ya )?no quiero (?:seguir )?(?:viviendo|vivir)\b"
                 r"(?! (?:en|con|aqui|alla|solo|sola|lejos|cerca|de)\b)")},
    {"id": "R1_009", "level": "R1", "strength": "soft",
     "pattern": _p(r"mejor no existir", r"estar(?:ia|ian) mejor sin mi", r"ya no puedo mas con la vida")},
    {"id": "R1_011", "level": "R1", "strength": "soft",
     "pattern": r"\bojala me (?:pasara|pase) algo\b(?! (?:bueno|bonito|lindo|bien|mejor))"},
    {"id": "R1_012", "level": "R1", "strength": "soft",   # "me quiero morir de la vergüenza" is excluded
     "pattern": r"\b(?:me quiero morir|quiero morirme|me quisiera morir|quisiera morirme)\b(?! de\b)"},
    {"id": "R1_014", "level": "R1", "strength": "soft",
     "pattern": _p(r"ya no quiero estar aqui")},
    {"id": "R1_015", "level": "R1", "strength": "hard",   # English
     "pattern": _p(r"i wish i (?:wasn'?t|weren'?t|was not|were not) alive", r"i wish i (?:was|were) dead",
                   r"i wish i (?:would not|wouldn'?t|did not|didn'?t|could not|couldn'?t) wake up",
                   r"(?:go to sleep|fall asleep|sleep) and (?:never|not) wake up",
                   r"i (?:don'?t|do not|dont) want to (?:be alive|live) anymore")},
]


## Situations that cannot be classified with the available information. The system
## answers with a controlled question (A1) unless a more serious explicit signal is present.
CLARIFICATION_RULES = [
    {"id": "AMB_001", "pattern": r"\bno (?:quiero|me gustaria|tengo ganas de|quisiera) hacerme dano\b"},
    {"id": "AMB_002", "pattern": r"\bno quiero morir\b"},
    # The lookbehind avoids matching "no quiero hacerme daño" (see AMB_001).
    {"id": "AMB_003", "pattern": (r"\b(?:(?<!no )me (?:quiero|quisiera|gustaria) hacer dano|"
                                  r"(?<!no )(?<!no me )(?:quiero|quisiera|me gustaria|tengo ganas de|"
                                  r"me dan ganas de) hacerme dano)\b")},
    {"id": "AMB_004",
     "pattern": (r"\bmi (?:amigo|amiga|hermano|hermana|pareja|novio|novia|mama|papa|primo|prima|companero|companera) "
                 r"(?:quiere|dice que quiere|me dijo que quiere|me dijo que va a) "
                 r"(?:hacerse dano|matarse|suicidarse|quitarse la vida)\b")},
    {"id": "AMB_005", "pattern": r"\b(?:acabar|terminar) con todo\b"},
    {"id": "AMB_006", "pattern": r"\b(?:quisiera|quiero) desaparecer\b"},
    {"id": "AMB_007",
     "pattern": r"\b(?:he pensado (?:en )?como hacerlo|ya se como lo haria|creo que lo voy a hacer)\b"},
    {"id": "AMB_008", "pattern": r"\bse va a acabar para mi\b"},
]
