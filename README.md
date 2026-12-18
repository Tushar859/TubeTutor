# TubeTutor

A small YouTube study assistant. Paste a YouTube link and TubeTutor reads the
video's transcript, then helps you study it:

- **Notes:** structured Markdown notes (title, overview, sections in video order,
  key points, summary), downloadable as a **PDF**.
- **Quiz:** single-correct multiple-choice questions (Easy / Medium / Hard / Mix),
  with a score, the correct answers and one-line explanations.
- **Chat:** ask questions about the video. Answers come **only** from the transcript;
  if something isn't in it, you get *"This isn't covered in the video."*

Works with English and Hindi/Hinglish videos that have captions (up to 2 hours).
Notes, quizzes and answers are always in English.

Built with Streamlit, LangChain, LangGraph, FAISS and Google Gemini.

---

## Requirements

- Python 3.10 or newer (tested on 3.11.5)
- A free Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey)
- Windows PowerShell (the commands below are written for it)

---

## Setup

Run these in the project folder.

**1. Create a virtual environment** (a private set of packages for this project):

```powershell
python -m venv venv
```

**2. Activate it.** Windows blocks scripts by default, so allow them for this
terminal window only, then activate. Do this in **every new terminal**:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```
```powershell
.\venv\Scripts\Activate.ps1
```

Your prompt should now start with `(venv)`.

**3. Install the packages.** The extra options help on slow connections. If it
still stops with "Read timed out", just run it again:

```powershell
pip install --timeout 120 --retries 10 -r requirements.txt
```

**4. Add your API key.** Copy the example file and paste your key after
`GOOGLE_API_KEY=` (no quotes, no spaces):

```powershell
Copy-Item .env.example .env
```
```powershell
notepad .env
```

**5. Check the setup:**

```powershell
python check_setup.py
```

You should see `Gemini says: Setup OK` and `Embedding length: 3072`.
(A "missing ScriptRunContext" warning is harmless.)

---

## Run

```powershell
.\venv\Scripts\python.exe -m streamlit run app.py
```

This form always uses the project's venv, even if you forgot to activate it.
The app opens at http://localhost:8501.

## How to use

1. Paste a YouTube link in the sidebar (`youtube.com/watch?v=...`, `youtu.be/...`
   or `youtube.com/shorts/...`) and click **Load video**. Or click
   **Try a sample video** on the welcome screen.
2. **Notes** tab: click **Generate notes** and watch them being written, then
   **Download PDF**.
3. **Quiz** tab: pick a difficulty and number of questions, click **Generate quiz**,
   answer, then **Submit**. After scoring you'll see **Retry N mistakes** (a mini-quiz
   of only the questions you got wrong, no AI call needed) and your **attempt
   history** for this video. **New quiz** starts over. Your answers stay put if you
   switch tabs mid-quiz.
4. **Chat** tab: type a question or click a suggestion. The answer types itself out
   as Gemini writes it. Open **Thought for Ns** to see the graph's steps, and
   **Sources** to see the transcript excerpts it used.

---

## Project structure

| File | What it does |
|---|---|
| `app.py` | Streamlit UI only: sidebar, the three tabs (Notes, Quiz, Chat), `session_state` |
| `config.py` | Loads `.env`, creates the Gemini LLM and embeddings, holds the tuning constants |
| `transcript.py` | Link → video ID → clean transcript text, with friendly error messages |
| `notes.py` | Notes chain (short or chunked) and Markdown → PDF |
| `quiz.py` | Pydantic quiz schema and the quiz LangGraph (generate → validate → retry) |
| `chat.py` | FAISS vector store and the RAG LangGraph (retrieve → generate) |
| `prompts.py` | Every prompt template in one place |
| `check_setup.py` | One-time check that your key and models work |
| `requirements.txt` | Pinned package versions |
| `.env.example` | Template for your `.env` (the real `.env` holds your key; never share it) |
| `.streamlit/config.toml` | The app's theme: colors, fonts, corners, light and dark modes |
| `static/logo.svg` | The TubeTutor logo (sidebar, header and browser tab) |

---

## How the code works

### Streamlit reruns and `session_state`

Streamlit runs `app.py` **from top to bottom on every click**. Normal variables are
lost each time, so anything we want to keep lives in `st.session_state`, a
dictionary that survives reruns:

| Key | Holds |
|---|---|
| `video_id`, `transcript` | The loaded video |
| `notes_md`, `notes_pdf` | Notes and the PDF bytes (made once per video) |
| `quiz`, `quiz_submitted`, `quiz_answer_<n>` | The quiz, whether it was submitted, your choices |
| `quiz_label`, `quiz_attempts` | The current quiz's level (or "Retry") and the score history for this video |
| `vector_store`, `chat_history` | The chat index and the conversation |

When a **new** video loads, `reset_video_state()` clears all of these, so nothing
from the old video can leak into the new one. Loading the **same** video again does
nothing. If a new link fails, the old video stays loaded.

The models are created with `@st.cache_resource`, so they're built once, not on
every rerun.

### Transcript (`transcript.py`, plain Python, no LLM)

```
link → urlparse → 11-character video ID
     → youtube-transcript-api: try English (en, en-US, en-GB, en-IN), then Hindi
     → check length (last caption's end time ≤ 2 hours)
     → join captions, remove [Music], ♪, >> and extra spaces → plain text
```

Every problem is raised as `ValueError("message for the user")`, so the UI needs
just one `except ValueError` to show it.

### Notes (`notes.py`, LangChain, no LangGraph)

```
words ≤ 6,000 → one call: NOTES_PROMPT | llm | StrOutputParser() → notes
words > 6,000 → split into ~6,000-word chunks (no overlap)
              → notes for part 1, 2, ... (one after another)
              → COMBINE_NOTES_PROMPT merges them → notes
notes → markdown-pdf → PDF bytes in memory
```

- `prompt | llm | parser` is **LCEL**: each step's output feeds the next.
- `generate_notes(text, on_progress)` takes a small function from `app.py` and calls
  it after each step. That's how the progress box updates while `notes.py` stays free
  of Streamlit (and easy to test).
- No overlap between chunks, because overlapping text would appear twice in the notes.
- **PDF styling:** `markdown_to_pdf()` colors code blocks with **Pygments** (the
  "friendly" theme), puts output blocks in grey boxes, gives Note/Tip/Warning boxes a
  violet bar, borders the tables, and stamps "Page N of M" on every page. The colors
  are in `_PDF_CSS` in `notes.py`.
- **Live writing:** `generate_notes(..., on_token=...)` uses `chain.stream()` instead of
  `chain.invoke()` for the *final* notes, and hands each new piece to `app.py`, which
  redraws the text. On long videos the per-part notes aren't streamed: they're an
  in-between step you never read.

### Quiz (`quiz.py`, LangGraph + structured output)

```
START ─► generate ─► validate ──(valid)────────────► END ✅
            ▲            │
            └────────────┤ (invalid, 1st attempt: retry with the problem list)
                         └──(invalid, 2nd attempt)──► END ❌ (error shown)
```

- **Structured output:** `llm.with_structured_output(Quiz)` makes Gemini return data
  matching the Pydantic models `Quiz` / `Question`. We never parse text.
- **State** (`QuizState`): one dictionary every node reads and updates (`quiz`,
  `errors`, `attempts`, ...).
- **Nodes** are plain functions `state → changes`. `generate` calls the LLM (adding
  the previous problems on a retry). `validate` checks: the number of questions,
  4 unique options per question, the answer being one of the options, and (Mix) the
  level counts.
- **Conditional edge:** `route_after_validate` returns `"generate"` (retry) or `END`.
- **Mix mode:** Python splits the count equally; leftovers go to Medium, then Easy
  (10 → 3 Easy / 4 Medium / 3 Hard).
- After validation the options are **shuffled**, because LLMs tend to put the right
  answer first.
- `graph.stream(..., stream_mode="updates")` reports each node as it finishes,
  which drives the progress box.

### Chat (`chat.py`, RAG + LangGraph)

```
PHASE 1, INDEXING (first question per video)
  transcript → RecursiveCharacterTextSplitter (1000 chars, 150 overlap)
             → Gemini embeddings (each chunk → 3072 numbers)
             → FAISS index in memory → session_state["vector_store"]

PHASE 2, ANSWERING (every question)
  START ─► retrieve ─► generate ─► END
  retrieve: embed the question, fetch the 4 closest chunks
  generate: CHAT_PROMPT (excerpts + question) | llm | parser
```

- **Embeddings** turn text into vectors where similar *meaning* means similar
  numbers. A question can match a chunk with no words in common, even across
  Hindi and English.
- **Overlap** keeps a sentence that was cut at a chunk boundary whole in one chunk.
- The prompt allows answers **only** from the excerpts. Otherwise the answer is
  *"This isn't covered in the video."*, and the Sources expander is hidden.
- Each question is answered on its own. History is shown, not sent to the LLM.
- **Typing effect:** `stream_answer()` runs the graph with two stream modes at once:
  `"updates"` (a node finished, which drives the *Thought for Ns* steps) and
  `"messages"` (the LLM's tokens inside the `generate` node), which
  `st.write_stream` shows as they arrive. `answer_question()` is the same thing
  without streaming, which is handy for tests.

### Settings you can tune (`config.py` and `.env`)

| Setting | Default | Effect |
|---|---|---|
| `GEMINI_MODEL` (`.env`) | `gemini-3.5-flash-lite` | The chat model. `gemini-3.5-flash` gives better quality but is slower. |
| `GEMINI_EMBEDDING_MODEL` (`.env`) | `models/gemini-embedding-001` | The embeddings model for chat |
| `NOTES_SINGLE_CALL_WORDS` | 6000 | Above this, notes are written in chunks. Set it to ~200 to watch chunking on a short video. |
| `MAX_VIDEO_SECONDS` | 7200 | The video length limit (2 hours) |
| `QUIZ_MIN` / `QUIZ_MAX` / `QUIZ_DEFAULT` | 3 / 15 / 5 | The quiz slider |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 1000 / 150 | Chat chunk size in characters. Smaller means more precise but less context. |
| `TOP_K` | 4 | How many chunks each chat answer sees |

### Theme and look (`.streamlit/config.toml`)

All colors and fonts live in `.streamlit/config.toml`, which Streamlit reads
automatically. There's no custom CSS, so the look survives Streamlit upgrades.

- **Accent:** violet `#7C3AED` (`primaryColor`) on buttons, links, sliders and tabs.
- **Fonts:** Plus Jakarta Sans for text, JetBrains Mono for code (Google Fonts;
  without internet the browser falls back to a system font).
- **Light and dark modes:** both are defined (`[theme.light]` / `[theme.dark]`), so
  you can switch in the app's ⋮ menu → Settings. The sidebar is deep indigo in both.

To restyle, change the values and rerun the app; no code changes needed. Keep
`primaryColor` dark enough that white button text stays readable.

Other touches in `app.py`:

- **Logo:** `st.logo("static/logo.svg")`, also used as the browser-tab icon.
- **Toasts:** "Notes ready!" / "Quiz ready!" pop up in the corner. They're queued in
  `session_state["pending_toast"]` and shown on the *next* run, because the
  `st.rerun()` right after generating would otherwise wipe them away.
- **Skeletons:** `st.skeleton` shimmers where the notes or quiz will appear, so the
  page doesn't jump while waiting.
- **Phone-friendly:** the video's stat cards sit in `st.grid(2, min_column_width=150)`,
  so they drop to one per row instead of cutting off text on narrow screens.

---

## Deploy (Streamlit Community Cloud)

1. Push this project to GitHub (`.env` is in `.gitignore`, so your key stays local).
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub, click
   **Create app**, and pick your repository, branch `main` and file `app.py`.
3. Under **Advanced settings → Secrets**, paste:
   ```toml
   GOOGLE_API_KEY = "your-key-here"
   GEMINI_MODEL = "gemini-3.5-flash-lite"
   WEBSHARE_PROXY_USERNAME = "your-webshare-username"
   WEBSHARE_PROXY_PASSWORD = "your-webshare-password"
   ```
   Streamlit Cloud turns these into environment variables, which `config.py`
   already reads, so no code change is needed.
4. Click **Deploy**. Every `git push` to `main` updates the app.

**Why the proxy?** YouTube blocks transcript requests from most cloud servers,
so on Streamlit Cloud "Load video" fails with "YouTube blocked the request".
With the two `WEBSHARE_PROXY_*` secrets set, `transcript.py` sends only the
transcript request through [Webshare](https://www.webshare.io) rotating proxies.
Buy a **Residential** plan: the free plan uses datacenter IPs, which YouTube
blocks too. The username and password are under *Proxy Settings* in Webshare's
dashboard. Locally, leave them out of `.env` and nothing changes.

---

## Troubleshooting

| Problem | Cause and fix |
|---|---|
| `Activate.ps1 cannot be loaded because running scripts is disabled` | Run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first, in the same terminal. |
| `ModuleNotFoundError: No module named 'langchain_...'` | The app was started with your global Python, not the venv. Use `.\venv\Scripts\python.exe -m streamlit run app.py`. |
| pip stops with `Read timed out` | Slow network. Rerun the install command; finished downloads are reused. |
| `404 NOT_FOUND ... no longer available to new users` | That Gemini model is retired for new keys. Set `GEMINI_MODEL` in `.env` to a current one (e.g. `gemini-3.5-flash-lite`). |
| `GOOGLE_API_KEY not found` | Create `.env` from `.env.example` and paste your key. |
| "YouTube blocked the request" | YouTube rate-limits transcript requests. Wait a few minutes. Cloud servers are usually blocked outright: set the Webshare proxy secrets (see *Deploy*). |
| `429` / quota errors | The Gemini free-tier rate limit. Wait a minute and try again. |
| App opens on port 8502 instead of 8501 | Another copy is still running. Stop it with Ctrl + C in its terminal. |

---

## Known limitations

- **Chat has no follow-up memory:** "explain that more" won't know what "that" is.
  Ask complete questions.
- **Auto-generated captions** (common on Hindi videos) contain mistakes, so results
  can be a little less precise.
- **Videos must have captions** in English or Hindi, and be at most 2 hours long.
- **Cloud hosting:** YouTube blocks many cloud-server IPs, so a hosted copy needs
  the optional Webshare proxy (a paid Residential plan) to load videos reliably.
  See *Deploy*.
