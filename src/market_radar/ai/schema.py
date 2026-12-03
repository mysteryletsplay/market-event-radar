"""Pydantic schemas for Claude's structured answers (German field names by design)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Szenario(BaseModel):
    ergebnis_beschreibung: str = Field(description="Was bei diesem Termin herauskommt")
    wahrscheinlichkeit_prozent: float = Field(description="Wahrscheinlichkeit in Prozent, 0-100")
    quelle: Literal["markt", "schaetzung"] = Field(
        description="'markt' nur bei recherchiertem Markt-Pricing, sonst 'schaetzung'"
    )
    erwartete_reaktion: str = Field(description="Wie der Markt eher reagiert")
    tendenz: Literal["long", "short", "abwarten"]
    betroffene_instrumente: list[str]
    begruendung: str


class SzenarioAntwort(BaseModel):
    szenarien: list[Szenario]
    zusammenfassung: str = Field(description="Kurze Einordnung in 1-3 Sätzen")
    quellen_hinweis: str = Field(
        description="Woher Markt-Wahrscheinlichkeiten stammen, oder dass es Schätzungen sind"
    )


class ErgebnisAntwort(BaseModel):
    """Classification of a released event (used for the follow-up message)."""

    ist_wert: str = Field(description="Veröffentlichter Ist-Wert, oder 'unbekannt'")
    abweichung: Literal["ueber_erwartung", "unter_erwartung", "im_rahmen", "unklar"]
    eingetretenes_szenario: int = Field(
        description="Nummer des eingetretenen Szenarios (1-basiert), 0 wenn keines passt"
    )
    einordnung: str = Field(description="Einordnung der Marktreaktion in 2-4 Sätzen")


def validate_scenarios(answer: SzenarioAntwort, tolerance: float) -> list[str]:
    """Return a list of problems (empty when the answer is acceptable)."""
    problems: list[str] = []
    count = len(answer.szenarien)
    if not 2 <= count <= 5:
        problems.append(f"Es müssen 2 bis 5 Szenarien sein, geliefert wurden {count}.")
    for i, szenario in enumerate(answer.szenarien, start=1):
        if not 0 <= szenario.wahrscheinlichkeit_prozent <= 100:
            problems.append(f"Szenario {i}: Wahrscheinlichkeit liegt nicht zwischen 0 und 100.")
    total = sum(s.wahrscheinlichkeit_prozent for s in answer.szenarien)
    if abs(total - 100) > tolerance:
        problems.append(f"Die Wahrscheinlichkeiten summieren sich auf {total:g} % statt auf 100 %.")
    return problems
