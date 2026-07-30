from pydantic import BaseModel


class Part(BaseModel):
    """One extracted block: either a table or a run of prose."""

    text: str
    is_table: bool


class Section(BaseModel):
    ticker: str
    item: str      # "Item 1A"
    title: str     # "Risk Factors"
    parts: list[Part]

    @property
    def text(self) -> str:
        """The section's full text, parts joined for length checks and display."""
        return "\n\n".join(part.text for part in self.parts)
    

class Chunk(BaseModel):
    text: str
    ticker: str
    item: str
    title: str
    chunk_index: int
    is_table: bool
    id: str
