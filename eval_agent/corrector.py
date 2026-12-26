"""Correction layer: fix wrong numbers from the source, flag the rest.

The judge proposes corrections. This module does not trust the proposal.
A correction is applied only when:
1. the original text appears in the answer, and
2. every number in the corrected text appears in the sources, and
3. the quoted source evidence appears in the sources.

Anything that fails a check, or has no source value, stays flagged with a
recommendation on how to fix it. Flagged text is never changed silently.
"""

import re
from typing import List, Tuple

from eval_agent.schemas import Correction

_NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?%?")
_WS_RE = re.compile(r"\s+")


def _norm(text: str) -> str:
    return _WS_RE.sub(" ", text.lower().replace(",", "")).strip()


def _numbers(text: str) -> List[str]:
    return [n.replace(",", "").rstrip("%") for n in _NUMBER_RE.findall(text)]


def _source_numbers(sources: List[str]) -> set:
    found = set()
    for source in sources:
        found.update(_numbers(source))
    return found


def apply_corrections(
    answer: str, corrections: List[Correction], sources: List[str]
) -> Tuple[str, List[Correction]]:
    """Validate proposed corrections and build the corrected answer.

    Returns (corrected_answer, validated_corrections). Corrected entries
    have status "corrected". Everything else has status "flagged" and a
    recommendation. The original answer text is only changed for
    validated corrections.
    """
    source_text = _norm("\n".join(sources))
    source_numbers = _source_numbers(sources)
    corrected_answer = answer
    validated: List[Correction] = []

    for item in corrections:
        original = item.original_text.strip()
        corrected = (item.corrected_text or "").strip()
        evidence = item.source_evidence.strip()
        recommendation = item.recommendation.strip()

        reason = ""
        if not corrected:
            reason = "No correct value was found in the source."
        elif original not in corrected_answer:
            reason = "The flagged text was not found in the answer, so it was not changed."
        elif not evidence or _norm(evidence) not in source_text:
            reason = "The quoted source evidence could not be verified in the source."
        elif not set(_numbers(corrected)).issubset(source_numbers):
            reason = "The corrected number does not appear in the source."

        if reason:
            if not recommendation:
                recommendation = (
                    "Check the source document for the correct value, then update "
                    "the answer. If the source has no value, remove the number or "
                    "mark it as unverified before publishing."
                )
            validated.append(
                Correction(
                    original_text=original,
                    corrected_text=None,
                    status="flagged",
                    source_evidence=evidence,
                    recommendation=f"{reason} {recommendation}",
                )
            )
            continue

        corrected_answer = corrected_answer.replace(original, corrected, 1)
        validated.append(
            Correction(
                original_text=original,
                corrected_text=corrected,
                status="corrected",
                source_evidence=evidence,
                recommendation=recommendation
                or "Corrected from the source. No further action needed.",
            )
        )

    return corrected_answer, validated
