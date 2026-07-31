"""Chunk extracted 10K text."""

from app.schemas import Section, Chunk

from app.config import MIN_SECTION_CHARS

from langchain_text_splitters import RecursiveCharacterTextSplitter


def _flush_prose(buffer: list[str], splitter, add_chunk) -> None:
    """Rejoin buffered prose parts and emit them as split chunks."""
    for piece in splitter.split_text("\n\n".join(buffer)):
        add_chunk(piece, is_table=False)


def chunk_sections(sections: list[Section]) -> list[Chunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    
    chunks: list[Chunk] = []

    for section in sections:
        if len(section.text) < MIN_SECTION_CHARS:
            continue
        
        header = f"{section.ticker} - {section.item}: {section.title}"
        parts = section.text.split("\n\n")
        
        index = 0
        buffer: list[str] = []
        
        def add_chunk(text: str, is_table: bool) -> None:
            """Append one chunk, with the section header prepended."""
            nonlocal index
            chunks.append(
                Chunk(
                    text=f"{header}\n\n{text}",
                    ticker=section.ticker,
                    item=section.item,
                    title=section.title,
                    chunk_index=index,
                    is_table=is_table,
                    id=f"{section.ticker}_{section.item.replace(' ', '_')}_{index}",
                )
            )
            index += 1
        
        for part in section.parts:
            if part.is_table:
                caption = buffer[-1] if buffer else ""
                if buffer:
                    _flush_prose(buffer, splitter, add_chunk)
                    buffer = []
                table_text = f"{caption}\n\n{part.text}" if caption else part.text
                add_chunk(table_text, is_table=True)
            else:
                buffer.append(part.text)

        if buffer:
            _flush_prose(buffer, splitter, add_chunk)
        
    return chunks