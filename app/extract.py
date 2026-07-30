"""Extract text from 10-K forms."""

import re

from bs4 import BeautifulSoup, Tag

from app.schemas import Section, Part

ITEM_PATTERN = re.compile(r"^\s*(Item\s+\d+[A-Z]?)\.\s*(.*)", re.I)

# CSS accepts several spellings for bold weight, and filing agents differ:
# Workiva emits font-weight:700, Microsoft's agent emits font-weight:bold.
BOLD_VALUES = ("bold", "700", "800", "900")


def _is_bold(style: str | None) -> bool:
    """Report whether an inline style declares a bold font weight.

    Filings carry no semantic markup, so weight is the only signal that a span
    is a heading. Both the keyword and the numeric spellings have to be checked
    — a selector matching only one silently finds zero headings in filings
    prepared by a different agent.
    """
    if not style:
        return False

    normalized = style.replace(" ", "").lower()
    return any(f"font-weight:{value}" in normalized for value in BOLD_VALUES)


def strip_hidden(soup: BeautifulSoup) -> None:
    """Remove every element hidden with display:none from the tree, in place.

    Inline XBRL filings carry a hidden header block holding the structured
    financial facts — context IDs, taxonomy URLs, period codes.

    Mutates the soup rather than returning a copy, so the caller's soup is
    modified directly.
    """
    for element in soup.find_all(
        style=lambda s: s and "display:none" in s.replace(" ", "")
    ):
        element.decompose()


def find_item_headings(soup: BeautifulSoup) -> list[Tag]:
    """Return the spans that are real Item section headings, in document order.

    Requires both bold styling and text beginning "Item N." — either alone
    produces false positives. The Item pattern by itself matches table of
    contents entries, running page headers, and cross-references in body text,
    none of which are bold.
    """
    bold_spans = soup.find_all("span", style=_is_bold)
    return [span for span in bold_spans if ITEM_PATTERN.match(span.get_text())]


def parse_heading(span: Tag) -> tuple[str, str]:
    """Split a heading span into its item label and section title.

    Headings arrive as a single string with non-breaking spaces between the
    label and the title, e.g. "Item 1A.\xa0\xa0\xa0\xa0Risk Factors", which
    becomes ("Item 1A", "Risk Factors").

    Raises:
        ValueError: The span's text does not match the Item heading pattern.
            Callers should only pass spans returned by find_item_headings.
    """
    match = ITEM_PATTERN.match(span.get_text())
    if match is None:
        raise ValueError(f"Not an item heading: {span.get_text()[:60]!r}")

    label = re.sub(r"\s+", " ", match.group(1)).strip()
    title = re.sub(r"\s+", " ", match.group(2)).strip().title()
    return label, title


def table_to_text(table: Tag) -> str | None:
    """Flatten an HTML table row-wise, or return None if it isn't real data.

    Rows are walked directly rather than parsed into a DataFrame. Filing tables
    use layout cells heavily — separate cells for the currency symbol, the
    figure, the percent sign, plus spacers — so a grid-based parser maps them
    to thirty sparse columns with duplicated values and no usable header.
    Dropping empty cells and joining what remains keeps each row on one line
    with its label, which is what makes a figure readable alongside the year
    that labels it.

    Returns None for layout artifacts rather than raising. A typical 10-K
    contains dozens of tables used purely for spacing and alignment.
    """
    rows = table.find_all("tr")
    if len(rows) < 2:
        return None

    if not any(char.isdigit() for char in table.get_text()):
        return None

    lines = []
    for row in rows:
        cells = [
            re.sub(r"\s+", " ", cell.get_text(separator=" ")).strip()
            for cell in row.find_all(["td", "th"])
        ]
        cells = [cell for cell in cells if cell and cell not in ("$", "%")]
        if cells:
            lines.append(" | ".join(cells))

    if len(lines) < 2:
        return None

    return "\n".join(lines)


def extract_sections(html: str, ticker: str) -> list[Section]:
    """Split a 10-K into its Item sections, with tables preserved as markdown.

    Section boundaries are the Item headings themselves. The document is flat —
    every heading's parent div is a direct sibling of every other section's
    content — so a section is everything between one heading's div and the
    next, walked sideways rather than descended into.

    The final section runs to the end of the document, since there is no
    following heading to stop at.
    """
    soup = BeautifulSoup(html, "html.parser")
    strip_hidden(soup)

    headings = find_item_headings(soup)
    # Identity-based membership: a sibling is a boundary if it is the same
    # object as some heading's containing div, not merely equal to it.
    boundaries = {heading.parent for heading in headings}

    sections = []
    for heading in headings:
        item, title = parse_heading(heading)
        parts = []

        for sibling in heading.parent.find_next_siblings():
            if sibling in boundaries:
                break

            table = sibling.find("table")
            if table is not None:
                table_text = table_to_text(table)
                if table_text is not None:
                    parts.append(Part(text=table_text, is_table=True))
                    continue

            text = re.sub(r"\s+", " ", sibling.get_text(separator=" ")).strip()
            if text:
                parts.append(Part(text=text, is_table=False))

        sections.append(
            Section(
                ticker=ticker,
                item=item,
                title=title,
                parts=parts,
            )
        )

    return sections