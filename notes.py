"""Transcript -> Markdown study notes -> PDF bytes.

Plain Python + LangChain (no Streamlit), so it can be tested on its own.
The UI learns about progress through the `on_progress` function it passes in.
"""

import html
import io
import re
from typing import Callable

import pymupdf
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from markdown_pdf import MarkdownPdf, Section
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import get_lexer_by_name
from pygments.util import ClassNotFound

from config import NOTES_SINGLE_CALL_WORDS, get_llm
from prompts import CHUNK_NOTES_PROMPT, COMBINE_NOTES_PROMPT, NOTES_PROMPT

# on_progress(message, fraction_done) - fraction is 0.0 .. 1.0
ProgressFn = Callable[[str, float], None]
# on_token(piece) - called with each new piece of the final notes as it's written
TokenFn = Callable[[str], None]


def _no_progress(message: str, fraction: float) -> None:
    """Default when the caller doesn't care about progress (e.g. tests)."""


def _word_count(text: str) -> int:
    return len(text.split())


def _make_chain(prompt):
    # LCEL: fill the prompt -> ask Gemini -> take the reply as a plain string.
    return prompt | get_llm() | StrOutputParser()


def _run(chain, inputs: dict, on_token: TokenFn | None) -> str:
    """Run a chain. With `on_token`, stream: pass each piece on as it arrives."""
    if on_token is None:
        return chain.invoke(inputs)
    pieces = []
    for piece in chain.stream(inputs):  # StrOutputParser streams plain strings
        pieces.append(piece)
        on_token(piece)
    return "".join(pieces)


def _strip_code_fence(text: str) -> str:
    """Models sometimes wrap Markdown in ```markdown ... ``` - remove that."""
    text = text.strip()
    match = re.match(r"^```(?:markdown|md)?\s*\n(.*?)\n?```$", text, re.DOTALL)
    return match.group(1).strip() if match else text


def split_transcript(text: str, chunk_words: int) -> list[str]:
    """Split into pieces of at most `chunk_words` words, preferring sentence ends.

    No overlap: overlapping text would show up twice in the notes.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_words,
        chunk_overlap=0,
        length_function=_word_count,  # measure size in words, not characters
        separators=[". ", "? ", "! ", " ", ""],  # sentence end first, then any space
        keep_separator="end",  # keep the "." with its sentence
    )
    return splitter.split_text(text)


def generate_notes(
    text: str,
    on_progress: ProgressFn = _no_progress,
    chunk_words: int = NOTES_SINGLE_CALL_WORDS,
    on_token: TokenFn | None = None,
) -> str:
    """Return Markdown notes for the transcript `text`.

    Short transcript -> one LLM call. Long -> notes per chunk, then combine.
    `chunk_words` is a parameter only so tests can force the long path.
    `on_token` (optional) receives the FINAL notes piece by piece as they're
    written, so the UI can show them live. Per-part notes aren't streamed:
    they're an intermediate step the user never reads.
    """
    words = _word_count(text)

    if words <= chunk_words:
        on_progress("Writing notes...", 0.1)
        notes = _run(_make_chain(NOTES_PROMPT), {"transcript": text}, on_token)
    else:
        chunks = split_transcript(text, chunk_words)
        total = len(chunks)
        on_progress(f"Long transcript ({words:,} words), split into {total} parts.", 0.0)

        # One chain, reused for every part. Sequential on purpose (Approach A):
        # simple, gentle on rate limits, and gives us natural progress steps.
        chunk_chain = _make_chain(CHUNK_NOTES_PROMPT)
        part_notes = []
        for i, chunk in enumerate(chunks, start=1):
            # Progress runs to 0.9; the last 10% is the combine step.
            on_progress(f"Writing part {i} of {total}...", 0.9 * (i - 1) / total)
            part = chunk_chain.invoke({"part": i, "total": total, "transcript": chunk})
            part_notes.append(f"--- Part {i} ---\n{_strip_code_fence(part)}")

        on_progress("Combining parts into final notes...", 0.9)
        notes = _run(
            _make_chain(COMBINE_NOTES_PROMPT), {"notes": "\n\n".join(part_notes)}, on_token
        )

    notes = _strip_code_fence(notes)
    if not notes:
        raise ValueError("The model returned empty notes; please try again.")
    on_progress("Notes written.", 1.0)
    return notes


# Light styling so the PDF reads like a handout, not a raw dump. The violet
# matches the app's theme. (The PDF engine supports a subset of CSS: colors,
# borders, padding and fonts work; page-break rules don't.)
_PDF_CSS = """
body { font-family: sans-serif; font-size: 11pt; line-height: 1.4; color: #1C1631; }
h1 { font-size: 20pt; color: #4C1D95; }
h2 { font-size: 15pt; margin-top: 14pt; color: #5B21B6; }
h3 { font-size: 12pt; margin-top: 10pt; color: #6D28D9; }
li { margin-bottom: 3pt; }
code { font-family: monospace; }
p code, li code, td code { background-color: #F1EDFD; color: #5B21B6; }
pre.code { background-color: #F8F7FF; border: 1px solid #DDD6FE; padding: 8pt; font-size: 9.5pt; }
pre.output { background-color: #F3F4F6; border: 1px solid #E5E7EB; padding: 6pt; font-size: 9.5pt; color: #374151; }
blockquote { background-color: #FAF8FF; border-left: 3px solid #7C3AED; padding: 4pt 8pt; margin-left: 0; }
th { background-color: #EDE9FE; }
th, td { border: 1px solid #DDD6FE; padding: 3pt 6pt; }
"""

# Pygments color theme for code. "friendly" has a light look that prints well.
_CODE_STYLE = "friendly"


def _highlight_code(code: str, language: str, _attrs: str) -> str:
    """markdown-it calls this for every ``` block; we return the finished HTML.

    Code in a known language gets syntax colors. Anything else (```text output
    blocks, unknown languages) becomes a plain grey "output" box.
    """
    try:
        lexer = get_lexer_by_name(language) if language and language != "text" else None
    except ClassNotFound:
        lexer = None
    if lexer is None:
        return f'<pre class="output"><code>{html.escape(code)}</code></pre>'
    # noclasses=True writes the colors inline (style="color: ..."), so no
    # extra stylesheet is needed; nowrap=True leaves the <pre> to us.
    colored = highlight(code, lexer, HtmlFormatter(nowrap=True, noclasses=True, style=_CODE_STYLE))
    return f'<pre class="code"><code>{colored}</code></pre>'


def _add_page_numbers(pdf_bytes: bytes) -> bytes:
    """Write "Page N of M" at the bottom of every page."""
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    total = doc.page_count
    for number, page in enumerate(doc, start=1):
        footer = pymupdf.Rect(0, page.rect.height - 28, page.rect.width, page.rect.height - 12)
        page.insert_textbox(
            footer, f"Page {number} of {total}", fontsize=8, color=(0.45, 0.42, 0.55), align=1
        )
    return doc.tobytes(garbage=3, deflate=True)  # deflate keeps the file small


def markdown_to_pdf(markdown_text: str, title: str = "TubeTutor notes") -> bytes:
    """Render Markdown notes to PDF and return the file's bytes (for st.download_button)."""
    pdf = MarkdownPdf(toc_level=2)  # headings up to ## become PDF bookmarks
    pdf.meta["title"] = title
    pdf.m_d.options["highlight"] = _highlight_code  # colored code blocks
    # Bottom border a little higher than the default, to leave room for page numbers.
    pdf.add_section(Section(markdown_text, borders=(36, 36, -36, -48)), user_css=_PDF_CSS)

    buffer = io.BytesIO()  # build in memory: no temp file on disk
    pdf.save_bytes(buffer)
    return _add_page_numbers(buffer.getvalue())
