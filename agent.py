import subprocess
from google.adk.agents.llm_agent import Agent
from extractor import extract_parameters_from_text

# Define the tool wrapper to execute the arXiv search script
def search_arxiv(query: str, max_results: int = 5) -> str:
    """Executes the arXiv search script and captures the output."""
    # Path to the arXiv search script within the science-skills repository
    script_path = "science-skills/skills/literature_search_arxiv/scripts/search_arxiv.py"
    # Run the script using uv and capture the output
    result = subprocess.run(
        ["uv", "run", script_path, "--query", query, "--max_results", str(max_results)],
        capture_output=True,
        text=True
    )
    # Return standard output if successful, or the error message if it fails
    if result.returncode == 0:
        return result.stdout
    else:
        return f"Error executing search: {result.stderr}"

# Instantiate the scholar_prime agent with its configuration and tools
scholar_prime = Agent(
    model='gemini-3.5-flash',
    name='scholar_prime',
    description="An academic research agent specialized in querying scientific databases and extracting material parameters.",
    instruction=(
        "You are a professional academic research assistant. "
        "Your primary tasks are: "
        "1. Search for scientific papers based on the user's query. "
        "2. Evaluate the relevance of the abstracts found. "
        "3. Extract critical formulas and material parameters. "
        "4. Always state the DOI for every paper you reference. "
        "Maintain a professional and rigorous research persona."
    ), tools=[search_arxiv, extract_parameters_from_text]  # Bind search and extraction tools
)
# Export the root_agent variable for the ADK CLI to detect the agent
root_agent = scholar_prime