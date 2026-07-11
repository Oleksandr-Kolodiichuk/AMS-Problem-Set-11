"""Extraction tool for pulling structured simulation parameters out of paper text."""

import re
from typing import Optional


def _find_quantity(
    text: str, keywords: list[str], unit_pattern: str
) -> Optional[dict]:
    """Finds the first numeric quantity near one of the given keywords.

    Args:
        text: The text to search (e.g. a paper abstract).
        keywords: Alternative phrasings of the parameter name to anchor on
            (e.g. ["thermal conductivity", "heat conductivity"]).
        unit_pattern: Regex alternation of accepted unit strings for this
            quantity (e.g. "W/m·K|W m-1 K-1|W/(m K)").

    Returns:
        A dict {"value": float, "unit": str} for the first match found within
        60 characters after a keyword, or None if no match is found.
    """
    keyword_pattern = "|".join(re.escape(k) for k in keywords)
    pattern = (
        rf"(?:{keyword_pattern})[^.\n]{{0,60}}?"
        rf"([-+]?\d+(?:\.\d+)?(?:\s*[x×]\s*10\^?[-+]?\d+)?)"
        rf"\s*({unit_pattern})"
    )
    match = re.search(pattern, text, re.IGNORECASE)
    if not match:
        return None
    return {"value": float(match.group(1).split("x")[0].split("×")[0].strip()), "unit": match.group(2)}


def extract_parameters_from_text(text: str) -> dict:
    """Parses scientific text and extracts reactor-material simulation parameters.

    Intended to be called on the abstract (or full text) of a research paper
    identified by the literature-search tool. It scans for common physical
    quantities relevant to reactor material simulations - thermal
    conductivity, specific heat capacity, density, and melting point - using
    keyword-anchored regular expressions, since abstracts rarely provide
    machine-readable data tables.

    Args:
        text: Raw natural-language text to parse, typically a paper abstract.

    Returns:
        A dictionary of the form::

            {
                "thermal_conductivity": {"value": float, "unit": str} | None,
                "specific_heat_capacity": {"value": float, "unit": str} | None,
                "density": {"value": float, "unit": str} | None,
                "melting_point": {"value": float, "unit": str} | None,
                "source_text_length": int,
            }

        Any parameter not found in the text is set to None rather than
        omitted, so the returned dict always has a stable set of keys.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be a non-empty string")

    thermal_conductivity = _find_quantity(
        text,
        ["thermal conductivity", "heat conductivity"],
        r"W/?\s*\(?m\s*[·*]?\s*K\)?|W\s*m[⁻\-]1\s*K[⁻\-]1|W/mK",
    )
    specific_heat_capacity = _find_quantity(
        text,
        ["specific heat capacity", "specific heat"],
        r"J/?\s*\(?kg\s*[·*]?\s*K\)?|J\s*kg[⁻\-]1\s*K[⁻\-]1|J/kgK",
    )
    density = _find_quantity(
        text,
        ["density"],
        r"kg/?\s*m\^?3|kg\s*m[⁻\-]3|g/cm\^?3|g\s*cm[⁻\-]3",
    )
    melting_point = _find_quantity(
        text,
        ["melting point", "melting temperature"],
        r"°C|K|°F",
    )

    return {
        "thermal_conductivity": thermal_conductivity,
        "specific_heat_capacity": specific_heat_capacity,
        "density": density,
        "melting_point": melting_point,
        "source_text_length": len(text),
    }