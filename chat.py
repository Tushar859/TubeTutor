"""RAG chat: transcript -> FAISS vector store, and a 2-node LangGraph to answer.

Graph:  START -> retrieve -> generate -> END
The answer can be streamed token by token (stream_answer) for a typing effect.

No Streamlit here; app.py keeps the vector store and history in session_state.
"""

from typing import Callable, Iterator, TypedDict

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import END, START, StateGraph

from config import CHUNK_OVERLAP, CHUNK_SIZE, TOP_K, get_embeddings, get_llm
from prompts import CHAT_PROMPT, NOT_COVERED


def build_vector_store(text: str) -> FAISS:
    """Phase 1 (once per video): split the transcript and index the chunks.

    Overlap keeps a sentence cut at a chunk boundary whole in one chunk;
    repeated text is harmless here (unlike in notes).
    """
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = splitter.split_text(text)
    # Embeds every chunk with Gemini and stores the vectors in memory (no database).
    return FAISS.from_texts(chunks, get_embeddings())


# --- Graph state --------------------------------------------------------------
class ChatState(TypedDict):
    question: str
    vector_store: FAISS  # passed in, so the graph itself holds no per-video data
    documents: list[Document]  # filled by retrieve
    answer: str  # filled by generate


# --- Nodes --------------------------------------------------------------------
def retrieve_node(state: ChatState) -> dict:
    """Find the TOP_K chunks whose meaning is closest to the question."""
    documents = state["vector_store"].similarity_search(state["question"], k=TOP_K)
    return {"documents": documents}


def generate_node(state: ChatState) -> dict:
    """Answer the question using only the retrieved chunks."""
    # Number the excerpts so the model sees them as separate pieces.
    context = "\n\n".join(
        f"[Excerpt {n}]\n{doc.page_content}" for n, doc in enumerate(state["documents"], start=1)
    )
    chain = CHAT_PROMPT | get_llm() | StrOutputParser()
    answer = chain.invoke({"context": context, "question": state["question"]})
    return {"answer": answer.strip()}


def build_chat_graph():
    graph = StateGraph(ChatState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("generate", generate_node)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", END)
    return graph.compile()


CHAT_GRAPH = build_chat_graph()  # compiled once; holds no per-user data


def is_not_covered(answer: str) -> bool:
    """True for the fallback reply, even if the model words it slightly differently."""
    return NOT_COVERED.lower().rstrip(".") in answer.lower()


def stream_answer(
    vector_store: FAISS,
    question: str,
    result: dict,
    on_step: Callable[[str], None] = lambda node: None,
) -> Iterator[str]:
    """Phase 2 (every question): run the graph, yielding the answer as it's written.

    Two stream modes at once:
    - "updates":  {node: changes} after each node -> on_step(node) for the UI
    - "messages": the LLM's tokens while `generate` runs -> yielded to the UI
    When the generator finishes, `result` holds "answer" and "sources".
    """
    state = {"question": question, "vector_store": vector_store, "documents": [], "answer": ""}
    for mode, payload in CHAT_GRAPH.stream(state, stream_mode=["updates", "messages"]):
        if mode == "updates":
            for node, changes in payload.items():
                state.update(changes)
                on_step(node)
        else:
            chunk, metadata = payload
            # Only the generate node's tokens are the answer.
            if metadata.get("langgraph_node") == "generate" and chunk.text:
                yield chunk.text
    result["answer"] = state["answer"]
    result["sources"] = [doc.page_content for doc in state["documents"]]


def answer_question(
    vector_store: FAISS,
    question: str,
    on_step: Callable[[str], None] = lambda node: None,
) -> tuple[str, list[str]]:
    """Non-streaming version: returns (answer, source snippets) when done."""
    result: dict = {}
    for _ in stream_answer(vector_store, question, result, on_step):
        pass  # just drain the tokens
    return result["answer"], result["sources"]
