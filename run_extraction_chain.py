"""Execution script for Exercise 4: Parameter Extraction & Verification.

Initializes the scholar_prime agent, runs a literature search through its
search_arxiv tool, selects the most relevant paper, feeds its abstract to the
extract_parameters_from_text tool, and writes the combined result (extracted
parameters + source DOI) to simulation_parameters.json.
"""

import json
from pathlib import Path
from typing import Optional

from agent import root_agent, search_arxiv
from extractor import extract_parameters_from_text

SEARCH_QUERY = (
    'abs:"thermal conductivity" AND (abs:cladding OR abs:zirconium OR abs:"nuclear fuel")'
)
RELEVANCE_QUERY = "thermal conductivity nuclear fuel cladding reactor material"
MAX_RESULTS = 5
OUTPUT_PATH = Path(__file__).parent / "simulation_parameters.json"


def parse_search_output(raw_output: str) -> dict:
    """Parses the search_arxiv tool output into a single result dict.

    The underlying search_arxiv.py script (science-skills repo) prints one
    JSON object per paper found instead of a single final object, so stdout
    is a stream of concatenated JSON documents. Only the last one is
    complete (it accumulates all papers seen so far), so it is the one used.

    Args:
        raw_output: Raw stdout captured from the search_arxiv CLI script.

    Returns:
        The last well-formed JSON object decoded from raw_output.
    """
    decoder = json.JSONDecoder()
    text = raw_output.strip()
    documents = []
    index = 0
    while index < len(text):
        text = text[index:].lstrip()
        if not text:
            break
        obj, end = decoder.raw_decode(text)
        documents.append(obj)
        text = text[end:]
        index = 0
    if not documents:
        raise ValueError("No JSON object found in search_arxiv output")
    return documents[-1]


def select_most_relevant_paper(papers: list[dict], query: str) -> dict:
    """Ranks candidate papers by keyword overlap between the query and text.

    Args:
        papers: List of paper dicts returned by the search_arxiv tool, each
            expected to have "title" and "summary" keys.
        query: The original search query used to judge topical relevance.

    Returns:
        The paper dict with the highest number of matching query keywords.
    """
    query_terms = {term.lower() for term in query.split() if len(term) > 3}

    def relevance_score(paper: dict) -> int:
        haystack = f"{paper.get('title', '')} {paper.get('summary', '')}".lower()
        return sum(1 for term in query_terms if term in haystack)

    return max(papers, key=relevance_score)


def resolve_doi(paper: dict) -> Optional[str]:
    """Returns the paper's DOI, falling back to the arXiv-assigned DOI.

    Args:
        paper: A paper dict as returned by the search_arxiv tool.

    Returns:
        The explicit "doi" field if present, otherwise the canonical
        10.48550/arXiv.<id> DOI that arXiv registers for every submission,
        or None if no arXiv id is available either.
    """
    if paper.get("doi"):
        return paper["doi"]
    arxiv_id = paper.get("id")
    if not arxiv_id:
        return None
    arxiv_id = arxiv_id.split("v")[0]  # drop the version suffix, e.g. "v1"
    return f"10.48550/arXiv.{arxiv_id}"


def main() -> None:
    # Step 1: initialize the scholar_prime agent (tools: search_arxiv, extract_parameters_from_text)
    agent = root_agent
    print(f"Initialized agent: {agent.name}")

    # Step 2: run the literature search tool bound to the agent
    search_output = search_arxiv(query=SEARCH_QUERY, max_results=MAX_RESULTS)
    search_result = parse_search_output(search_output)
    if search_result.get("status") != "success" or not search_result.get("papers"):
        raise RuntimeError(f"Literature search failed or returned no papers: {search_result}")

    # Step 3: identify the most relevant paper
    best_paper = select_most_relevant_paper(search_result["papers"], RELEVANCE_QUERY)
    print(f"Most relevant paper: {best_paper.get('title')}")

    # Step 4: feed the abstract text to the extractor tool
    abstract = best_paper.get("summary", "")
    parameters = extract_parameters_from_text(abstract)

    # Step 5: verify whether any quantitative value was actually found.
    # Abstracts are prose summaries and frequently omit inline numeric data
    # (that detail usually lives in tables in the paper body), so a null
    # result here reflects the source text rather than an extractor bug.
    found_any = any(
        value is not None
        for key, value in parameters.items()
        if key != "source_text_length"
    )
    verification = (
        "quantitative value(s) found in abstract text"
        if found_any
        else "no quantitative values present in abstract text; "
        "full paper body would need to be consulted for numeric data"
    )

    # Step 6: assemble and write the resulting JSON object
    result = {
        "source_paper": {
            "title": best_paper.get("title"),
            "arxiv_id": best_paper.get("id"),
            "doi": resolve_doi(best_paper),
            "authors": best_paper.get("authors", []),
            "published": best_paper.get("published"),
        },
        "extracted_parameters": parameters,
        "verification": verification,
    }

    OUTPUT_PATH.write_text(json.dumps(result, indent=2))
    print(f"Wrote extracted parameters to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()