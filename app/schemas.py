from pydantic import BaseModel


class Section(BaseModel):
    ticker: str
    item: str      # "Item 1A"
    title: str     # "Risk Factors"
    text: str      # extracted content, prose + markdown tables