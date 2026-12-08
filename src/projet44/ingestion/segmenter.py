"""Découpage d'un contrat en sections, en conservant les positions (offsets) dans le texte.

Stratégie : on repère les débuts de section (« 1. », « 12.3 », « ARTICLE IV », « Section 5 »,
lignes en MAJUSCULES). Si on en trouve trop peu, on découpe par paragraphes regroupés.
Les sections trop longues sont recoupées pour tenir dans le contexte du LLM.
"""
import re

from ..schemas import Section

HEADING = re.compile(
    r"^\s*(?:"
    r"(?:ARTICLE|Article|SECTION|Section)\s+[0-9IVXLC]+[.:]?"   # ARTICLE IV / Section 5
    r"|\d{1,2}(?:\.\d{1,2})*\.?\s+[A-Z][^\n]{0,80}"             # 1. Definitions / 12.3 Term
    r"|[A-Z][A-Z \-&,]{4,60}$"                                  # LIGNE EN MAJUSCULES
    r")",
    re.MULTILINE,
)

MAX_CHARS = 3000
MIN_CHARS = 80


def segment(text: str) -> list[Section]:
    starts = sorted({m.start() for m in HEADING.finditer(text)})
    if len(starts) < 5:                      # pas de structure claire -> paragraphes
        starts = [0] + [m.end() for m in re.finditer(r"\n\s*\n", text)]
    if not starts or starts[0] != 0:
        starts = [0] + starts
    bounds = list(zip(starts, starts[1:] + [len(text)]))

    # fusionner les morceaux trop courts avec le suivant
    merged: list[tuple[int, int]] = []
    for s, e in bounds:
        if merged and (merged[-1][1] - merged[-1][0]) < MIN_CHARS:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))

    # recouper les morceaux trop longs (à une fin de phrase si possible)
    pieces: list[tuple[int, int]] = []
    for s, e in merged:
        while e - s > MAX_CHARS:
            cut = text.rfind(". ", s, s + MAX_CHARS)
            cut = cut + 1 if cut > s + MAX_CHARS // 2 else s + MAX_CHARS
            pieces.append((s, cut))
            s = cut
        pieces.append((s, e))

    sections = []
    for i, (s, e) in enumerate(pieces):
        chunk = text[s:e]
        if not chunk.strip():
            continue
        title = chunk.strip().split("\n", 1)[0][:80]
        sections.append(Section(id=f"S{i:03d}", title=title, text=chunk, start=s, end=e))
    return sections
