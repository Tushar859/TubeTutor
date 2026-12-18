"""Settings and model setup for TubeTutor.

Every other file imports its LLM, embeddings and tuning numbers from here,
so there is exactly one place to change them.
"""

import os

import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

# Read .env into environment variables, so the API key never appears in code.
load_dotenv()

# --- Model names (from .env, with safe defaults) ---------------------------
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "models/gemini-embedding-001")

# --- Tuning constants (change here, every feature picks them up) -----------
# Notes: transcripts up to this many words get notes in ONE LLM call;
# longer ones are split into chunks of this size (Approach A).
NOTES_SINGLE_CALL_WORDS = 6000

# Videos longer than this are rejected (2 hours), to keep cost and time sane.
MAX_VIDEO_SECONDS = 2 * 60 * 60

# Quiz slider limits.
QUIZ_MIN = 3
QUIZ_MAX = 15
QUIZ_DEFAULT = 5

# Chat (RAG): chunk size in characters, overlap so sentences cut at a
# boundary still appear whole in one chunk, and how many chunks to retrieve.
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
TOP_K = 4


def get_api_key() -> str:
    """Return the Gemini key, or stop with a message that says how to fix it."""
    key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "GOOGLE_API_KEY not found. Copy .env.example to .env and add your key."
        )
    return key


# @st.cache_resource keeps ONE model object alive across Streamlit reruns.
# Without it, every button click would rebuild the client from scratch.
@st.cache_resource
def get_llm() -> ChatGoogleGenerativeAI:
    # No temperature setting: Gemini 3.x models use fixed sampling and would
    # only print a warning that it is ignored. Faithfulness comes from prompts.
    return ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        google_api_key=get_api_key(),
    )


@st.cache_resource
def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    return GoogleGenerativeAIEmbeddings(
        model=GEMINI_EMBEDDING_MODEL,
        google_api_key=get_api_key(),
    )
