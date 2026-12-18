"""One-time setup check: can we reach Gemini's chat model and embeddings?

Run:  python check_setup.py
You can delete this file once it passes.

Note: config.py uses Streamlit's cache. Outside `streamlit run` Streamlit may
print a harmless "No runtime found" warning - ignore it.
"""

from config import GEMINI_EMBEDDING_MODEL, GEMINI_MODEL, get_embeddings, get_llm


def explain(error: Exception, setting: str) -> str:
    """Turn a raw API error into a hint a human can act on."""
    text = str(error).lower()
    if "api key" in text or "api_key" in text or "permission" in text or "401" in text or "403" in text:
        return "Gemini rejected the key - check GOOGLE_API_KEY in .env (Google AI Studio)."
    if "not found" in text or "404" in text:
        return f"Model name not found - check {setting} in .env."
    if "429" in text or "quota" in text or "resource" in text:
        return "Rate limit / quota hit - wait a minute and try again."
    return "Unexpected error - see the details above."


def main() -> None:
    print(f"1) Chat model: {GEMINI_MODEL}")
    try:
        reply = get_llm().invoke("Reply with exactly: Setup OK")
        # .text gives the plain string, even if the model returns content parts.
        print("   Gemini says:", reply.text.strip())
    except Exception as e:  # broad on purpose: this is a diagnostic script
        print("   FAILED:", e)
        print("   Hint:", explain(e, "GEMINI_MODEL"))
        return

    print(f"2) Embedding model: {GEMINI_EMBEDDING_MODEL}")
    try:
        vector = get_embeddings().embed_query("Hello from TubeTutor")
        print("   Embedding length:", len(vector))
    except Exception as e:
        print("   FAILED:", e)
        print("   Hint:", explain(e, "GEMINI_EMBEDDING_MODEL"))
        return

    print("\nAll good - setup is complete.")


if __name__ == "__main__":
    main()
