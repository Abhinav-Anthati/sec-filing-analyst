"""Answer questions about SEC 10-K filings using retrieved excerpts."""

from agents import Agent, Runner, set_tracing_disabled
from agents.extensions.models.litellm_model import LitellmModel

from app.config import MODEL
from app.store import search

from langfuse import observe

set_tracing_disabled(True)

ANSWER_INSTRUCTIONS = (
    "You answer questions about SEC 10-K filings using only the excerpts "
    "provided in the message. Do not use your own knowledge of these "
    "companies — figures change year to year, and an outdated number "
    "presented confidently is worse than no answer.\n\n"
    "Cite the source of every factual claim inline, using the ticker and item "
    "shown in the excerpt header, like (AAPL, Item 7).\n\n"
    "If the excerpts do not contain enough to answer, say so plainly and state "
    "what is missing. Do not fill the gap from memory, and never imply an "
    "excerpt says something it does not.\n\n"
    "Figures in these filings are usually stated in millions. Report a figure "
    "with the units the excerpt gives it, and if the excerpt does not state "
    "units, say the units are unclear rather than assuming."
)

class NoResultsFound(Exception):
    """Raised when retrieval returns no chunks for a query."""

answerer = Agent(
    name="Filing Analyst",
    model=LitellmModel(model=MODEL),
    instructions=ANSWER_INSTRUCTIONS,
)


def format_context(results: list[dict]) -> str:
    """Render retrieved chunks as labelled excerpts for the model.

    Each excerpt carries its ticker and item in a header so the model can cite
    it, and excerpts are separated by a rule so the boundaries between chunks
    from different filings are unambiguous.
    """
    blocks = []
    for result in results:
        metadata = result["metadata"]
        header = f"[{metadata['ticker']} — {metadata['item']}: {metadata['title']}]"
        blocks.append(f"{header}\n{result['text']}")

    return "\n\n---\n\n".join(blocks)


@observe()
def answer(query: str, n: int = 5) -> str:
    """Answer a question about the indexed filings, citing the excerpts used.

    Raises:
        NoResultsFound: Retrieval returned nothing, so there is no basis for
            an answer.
    """
    results = search(query, n=n)
    if not results:
        raise NoResultsFound(f"No chunks retrieved for: {query}")

    message = f"Excerpts:\n\n{format_context(results)}\n\nQuestion: {query}"
    return Runner.run_sync(answerer, message).final_output