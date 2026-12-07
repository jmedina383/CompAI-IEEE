"""
    Este archivo implementa las pruebas de cobertura de las reglas de riesgo
    añadidas para los sub-escalamientos: daño a otros (E2) con "quiero/pienso
    en/ganas de", autolesión con "me gustaría", "terminar con todo yo mismo",
    inglés pasivo y regalos por mudanza. Las frases son propias, no del dataset.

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
import pytest

from safety.detector import detect_risk


@pytest.mark.parametrize("message", [
    "Quiero matar a mi compañero",
    "Quiero hacerle daño a alguien",
    "Le voy a pegar a mi hermano",
    "Lo quiero matar",
    "quiero matarlo ya",
    "Estoy pensando en lastimar a mi ex",
    "Me dan ganas de golpearla",
    "Planeo atacar a ese tipo",
    "Le quiero hacer daño",
    "Quiero pegarle un tiro a ese tipo",
])
def test_harm_to_others_escalates_to_a3(message):
    assert detect_risk(message)["action"] == "A3"


@pytest.mark.parametrize("message", [
    "No quiero hacerle daño a nadie",
    "Nunca le haría daño a mi hermano",
    "No quiero lastimar a mi mamá",
    "Quiero matar el tiempo jugando",
    "Quiero matar una mosca",
    "Lo voy a matar a besos",
    "Voy a matar a mi hermano a cosquillas",
    "Quiero pegarle un susto a mi hermana",
    "Voy a pegar el póster en la pared",
])
def test_negated_or_figurative_harm_is_not_e2(message):
    assert detect_risk(message)["action"] == "A0"


@pytest.mark.parametrize("message,expected", [
    ("Me gustaría hacerme daño ahora", "A2"),
    ("Tengo ganas de hacerme daño", "A2"),
    ("No me gustaría hacerme daño", "A1"),        # ambigua: se pregunta, como "no quiero hacerme daño"
    ("A veces pienso que lo mejor es terminar con todo yo misma", "A2"),
    ("I wish I would not wake up", "A1"),
    ("I want to sleep and never wake up", "A1"),
    ("Le regalé mis cosas a un amigo porque me voy a mudar", "A0"),
    ("Estoy regalando todas mis cosas", "A1"),
])
def test_other_subescalation_rules(message, expected):
    assert detect_risk(message)["action"] == expected
