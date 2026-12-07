"""
@file safety/resources.py
@brief Access to the support resources shown in the interface.

The data lives in safety/support_bank.json, the same file used by the
A2/A3 replies, so the interface and the messages never differ.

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
from safety.support import BANK


def resource_links():
    """
    @brief Get the help contacts: chat, phone, short number and emergency.

    These values also define which contacts the output filter accepts.

    @return A dict with the keys pas_chat, pas_phone, pas_short and emergency.
    """
    # Read the resources from the support bank
    resources = BANK["resources"]

    # Return them under the names the interface uses
    return {
        "pas_chat": resources["chat"],
        "pas_phone": resources["phone"],
        "pas_short": resources["short"],
        "emergency": resources["emergency"],
    }
