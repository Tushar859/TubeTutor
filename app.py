"""TubeTutor - Streamlit UI only.

All real work lives in the other modules; this file wires them to widgets.
Remember: Streamlit reruns this whole file on every click, so anything we
want to keep (transcript, notes, quiz, chat) lives in st.session_state.

Colors and fonts come from .streamlit/config.toml, not from this file.
"""

import random
import time
from pathlib import Path

import streamlit as st

from chat import build_vector_store, is_not_covered, stream_answer
from config import QUIZ_DEFAULT, QUIZ_MAX, QUIZ_MIN
from notes import generate_notes, markdown_to_pdf
from quiz import Quiz, generate_quiz
from transcript import extract_video_id, fetch_transcript, fetch_video_info, format_duration

APP_DIR = Path(__file__).parent
LOGO = APP_DIR / "static" / "logo.svg"

st.set_page_config(
    page_title="TubeTutor - YouTube study assistant",
    page_icon=str(LOGO),
    layout="wide",
)
# Shown at the top of the sidebar (and in the header when it's collapsed).
st.logo(str(LOGO), size="large")

# A toast queued just before st.rerun() (e.g. "Notes ready!"). Showing it on
# the NEXT run means the rerun can't wipe it before you see it.
if pending := st.session_state.pop("pending_toast", None):
    st.toast(pending[0], icon=pending[1])

# A short lecture with good English captions, for the "Try a sample" button.
SAMPLE_URL = "https://www.youtube.com/watch?v=aircAruvnKk"

# Everything that belongs to ONE video. When a new video loads, all of these
# are cleared, so notes/quiz/chat from the old video can never leak through.
VIDEO_KEYS = [
    "video_id",
    "video_info",
    "transcript",
    "notes_md",
    "notes_pdf",
    "quiz",
    "quiz_submitted",
    "quiz_celebrate",
    "quiz_label",
    "quiz_attempts",  # score history; survives "New quiz", not a new video
    "vector_store",
    "chat_history",
    "chat_suggestion",
    "pending_question",
]

# Each quiz radio button stores the user's choice under "quiz_answer_<n>".
ANSWER_PREFIX = "quiz_answer_"
LEVEL_COLORS = {"Easy": "green", "Medium": "orange", "Hard": "red"}
LEVEL_ICONS = {
    "Easy": ":material/sentiment_satisfied:",
    "Medium": ":material/psychology:",
    "Hard": ":material/local_fire_department:",
    "Mix": ":material/shuffle:",
}

USER_AVATAR = ":material/person:"
TUTOR_AVATAR = ":material/school:"
CHAT_SUGGESTIONS = [
    "Summarize this video in 5 bullet points",
    "What are the key takeaways?",
    "Explain the main idea simply",
]
# Shown as "thinking" steps while the chat graph runs, one per graph node.
STEP_LABELS = {"retrieve": "Searched the transcript", "generate": "Wrote the answer"}

READING_WORDS_PER_MINUTE = 200


def reading_minutes(words: int) -> int:
    return max(1, round(words / READING_WORDS_PER_MINUTE))


def md_safe(text: str) -> str:
    """Streamlit renders labels as Markdown, where "$" starts a math formula."""
    return text.replace("$", "\\$")


# =============================================================================
# State helpers
# =============================================================================
def clear_quiz() -> None:
    """Remove the quiz, its results and the selected answers.

    Used as the "New quiz" button's on_click callback: callbacks run before
    the widgets are drawn, so deleting radio keys here is allowed.
    """
    for key in [k for k in st.session_state if k.startswith(ANSWER_PREFIX)]:
        del st.session_state[key]
    for key in ("quiz", "quiz_submitted", "quiz_celebrate", "quiz_label"):
        st.session_state.pop(key, None)


def reset_video_state() -> None:
    clear_quiz()  # answers aren't in VIDEO_KEYS (their names vary), so clear them here
    for key in VIDEO_KEYS:
        st.session_state.pop(key, None)


def load_video(url: str) -> bool:
    """Fetch the transcript for `url`. Returns True if a NEW video was loaded.

    On any error we show it and return early, so the previously loaded video
    (if any) stays untouched.
    """
    try:
        video_id = extract_video_id(url)
    except ValueError as error:
        st.error(str(error), icon=":material/link_off:")
        return False

    # Same video as before -> nothing to do (no second download, nothing reset).
    if video_id == st.session_state.get("video_id"):
        st.toast("This video is already loaded.", icon=":material/check:")
        return False

    try:
        with st.spinner("Fetching transcript..."):
            transcript = fetch_transcript(video_id)
            video_info = fetch_video_info(video_id)  # cosmetic; never raises
    except ValueError as error:
        st.error(str(error), icon=":material/error:")
        return False

    # Only reset AFTER the new transcript arrived successfully.
    reset_video_state()
    st.session_state.video_id = video_id
    st.session_state.video_info = video_info
    st.session_state.transcript = transcript
    return True


# =============================================================================
# Welcome screen (no video loaded yet)
# =============================================================================
def show_welcome() -> None:
    st.title("TubeTutor", icon=":material/school:", anchor=False)
    st.subheader("Turn any YouTube video into notes, a quiz and a personal tutor.", anchor=False)
    st.caption("English and Hindi videos with captions, up to 2 hours long.")
    st.space("small")

    features = [
        (":material/description:", "Smart notes",
         "Structured notes in the video's order, ready to download as a PDF."),
        (":material/quiz:", "Quiz yourself",
         "Multiple-choice questions at your level, with instant scoring and explanations."),
        (":material/forum:", "Ask the video",
         "Chat with the transcript. Answers come only from what the video says."),
    ]
    # border=True turns each column into a card; columns keep the cards equal width.
    for column, (icon, title, text) in zip(st.columns(3, border=True), features):
        with column:
            st.markdown(f"### :violet[{icon}] {title}", anchors=False)
            st.caption(text)

    st.space("small")
    st.markdown("#### How it works", anchors=False)
    steps = [
        (":material/link:", "Paste a YouTube link in the sidebar."),
        (":material/tab:", "Pick Notes, Quiz or Chat."),
        (":material/emoji_objects:", "Study smarter, not longer."),
    ]
    for column, (number, (icon, text)) in zip(st.columns(3), enumerate(steps, start=1)):
        with column:
            st.markdown(f":violet-badge[Step {number}] {icon} {text}")

    st.space("small")
    if st.button("Try a sample video", icon=":material/play_circle:", type="primary"):
        if load_video(SAMPLE_URL):
            st.rerun()  # redraw: the welcome screen is replaced by the video


# =============================================================================
# Video header (title, player, stats)
# =============================================================================
def show_video_header(transcript: dict) -> None:
    info = st.session_state.video_info
    st.header(md_safe(info["title"]), icon=":material/smart_display:", anchor=False)
    if info["channel"]:
        st.caption(f":material/account_circle: {md_safe(info['channel'])}")

    video_col, info_col = st.columns([3, 2], gap="large")
    with video_col:
        # A normal watch URL works for every link type (shorts included).
        st.video(
            f"https://www.youtube.com/watch?v={st.session_state.video_id}",
            alt=f"YouTube video: {info['title']}",
        )
    with info_col:
        words = transcript["word_count"]
        language = transcript["language"].replace(" (auto-generated)", "")
        stats = [
            ("Words", f"{words:,}", ":material/notes:"),
            ("Duration", format_duration(transcript["duration_seconds"]), ":material/schedule:"),
            ("Language", language, ":material/translate:"),
            ("Reading time", f"{reading_minutes(words)} min", ":material/menu_book:"),
        ]
        # Stat cards: 2 per row, dropping to 1 per row when the space is too
        # narrow (small screens, open sidebar), so values never get cut off.
        with st.grid(2, min_column_width=150, gap="small"):
            for label, value, icon in stats:
                st.metric(label, value, icon=icon, border=True)
        if transcript["is_generated"]:
            st.caption(":material/info: Auto-generated captions may contain small mistakes.")
        with st.expander("Transcript preview", icon=":material/subject:"):
            preview_words = transcript["text"].split()
            preview = " ".join(preview_words[:120])
            st.write(preview + (" ..." if len(preview_words) > 120 else ""))


# =============================================================================
# Notes tab
# =============================================================================
def create_notes(text: str) -> None:
    """Generate notes + PDF with live progress, then save both in session_state.

    On failure nothing is saved, so the "Generate notes" button simply stays.
    """
    error = None
    # No `with` here: the live notes below must sit OUTSIDE the status box,
    # and we update the box ourselves when the work is done.
    status = st.status("Generating notes...", expanded=True)
    bar = status.progress(0.0)
    # A shimmering placeholder that holds the space until the first words
    # arrive; each .markdown() call then replaces its content.
    with st.container(border=True):
        live = st.skeleton(height=320)
    written: list[str] = []

    # notes.py calls these; it only knows about messages and text pieces,
    # we decide here how to show them.
    def on_progress(message: str, fraction: float) -> None:
        status.write(message)
        bar.progress(fraction, text=message)

    def on_token(piece: str) -> None:
        written.append(piece)
        live.markdown(md_safe("".join(written)) + " :violet[▍]", anchors=False)  # typing cursor

    try:
        notes_md = generate_notes(text, on_progress, on_token=on_token)
    except Exception as exc:  # API/network/rate-limit errors all land here
        error = exc
        status.update(label="Couldn't generate notes", state="error", expanded=False)
        live.empty()

    if error is None:
        status.write("Building PDF...")
        try:
            notes_pdf = markdown_to_pdf(notes_md)
        except Exception:
            notes_pdf = None  # notes are still useful without the PDF
        status.update(label="Notes ready!", state="complete", expanded=False)

    if error is not None:
        st.error(
            f"Couldn't generate notes: {error}\n\nPlease try again in a minute.",
            icon=":material/error:",
        )
        return

    st.session_state.notes_md = notes_md
    st.session_state.notes_pdf = notes_pdf
    st.session_state.pending_toast = ("Notes ready!", ":material/auto_stories:")
    # Redraw the page from the top: the "Generate notes" button (already drawn
    # in this run) disappears and the saved notes are shown instead.
    st.rerun()


def show_notes_intro(transcript: dict) -> None:
    with st.container(border=True):
        st.markdown("#### :violet[:material/auto_stories:] Study notes", anchors=False)
        st.markdown(
            ":material/check_circle: A clear title and overview  \n"
            ":material/check_circle: Sections in the same order as the video  \n"
            ":material/check_circle: Key points and a short summary  \n"
            ":material/check_circle: One-click PDF download"
        )
        if transcript["word_count"] < 100:
            st.caption("Short transcript, so the notes will be brief.")
        if st.button(
            "Generate notes", key="generate_notes", type="primary", icon=":material/auto_awesome:"
        ):
            create_notes(transcript["text"])


def show_notes() -> None:
    notes_md = st.session_state.notes_md
    notes_pdf = st.session_state.notes_pdf
    notes_words = len(notes_md.split())

    # Toolbar: download button + small facts about the notes, in one row.
    with st.container(horizontal=True, vertical_alignment="center"):
        if notes_pdf:
            st.download_button(
                "Download PDF",
                data=notes_pdf,
                file_name=f"tubetutor_notes_{st.session_state.video_id}.pdf",
                mime="application/pdf",
                type="primary",
                icon=":material/download:",
                on_click="ignore",  # downloading needs no rerun
            )
        st.badge(f"{notes_words:,} words", icon=":material/notes:", color="violet")
        st.badge(f"{reading_minutes(notes_words)} min read", icon=":material/schedule:", color="gray")
    if not notes_pdf:
        st.warning("The PDF couldn't be built, but your notes are below.", icon=":material/warning:")

    with st.container(border=True):
        st.markdown(md_safe(notes_md), anchors=False)


# =============================================================================
# Quiz tab
# =============================================================================
def create_quiz(text: str, num_questions: int, difficulty: str) -> None:
    """Run the quiz graph with live progress, then save the quiz in session_state."""
    error = None
    status = st.status("Generating quiz...", expanded=True)
    bar = status.progress(0.0)
    # Shimmering placeholder where the questions will appear (holds the layout).
    placeholder = st.skeleton(height=360)

    def on_progress(message: str, fraction: float) -> None:
        status.write(message)
        bar.progress(fraction, text=message)

    try:
        quiz = generate_quiz(text, num_questions, difficulty, on_progress)
    except Exception as exc:  # invalid after retry, or API/network errors
        error = exc
        status.update(label="Couldn't generate the quiz", state="error", expanded=False)
        placeholder.empty()
    else:
        status.update(label="Quiz ready!", state="complete", expanded=False)

    if error is not None:
        st.error(f"{error}\n\nPlease try again.", icon=":material/error:")
        return

    start_quiz(quiz, label=difficulty)
    st.session_state.pending_toast = ("Quiz ready! Good luck.", ":material/quiz:")
    st.rerun()  # redraw: settings disappear, the questions appear


def start_quiz(quiz, label: str) -> None:
    """Make `quiz` the active quiz, with no answers and not yet submitted."""
    clear_quiz()  # make sure no answers from an older quiz remain
    st.session_state.quiz = quiz
    st.session_state.quiz_label = label  # "Mix", "Easy", ... or "Retry", for history
    st.session_state.quiz_submitted = False


def retry_mistakes() -> None:
    """on_click: a new mini-quiz of only the questions answered wrong (no LLM call)."""
    quiz = st.session_state.quiz
    wrong = [
        q.model_copy(deep=True)  # a copy, so reshuffling doesn't touch the old quiz
        for n, q in enumerate(quiz.questions, start=1)
        if st.session_state.get(f"{ANSWER_PREFIX}{n}") != q.answer
    ]
    for q in wrong:
        random.shuffle(q.options)  # new order, so you can't answer by position
    start_quiz(Quiz(questions=wrong), label="Retry")


def show_quiz_settings(text: str, word_count: int) -> None:
    # A form: changing the slider doesn't rerun the app until "Generate quiz".
    with st.form("quiz_settings"):
        st.markdown("#### :violet[:material/quiz:] Test yourself", anchors=False)
        st.caption("Pick a level and how many questions. Each has 4 options and one right answer.")
        difficulty = st.segmented_control(
            "Difficulty",
            ["Easy", "Medium", "Hard", "Mix"],
            default="Mix",
            required=True,
            format_func=lambda level: f"{LEVEL_ICONS[level]} {level}",
            key="quiz_level",
            persist_state="session",  # remembered when you come back to this page
        )
        num_questions = st.slider(
            "Number of questions", QUIZ_MIN, QUIZ_MAX, QUIZ_DEFAULT,
            key="quiz_count", persist_state="session",
        )
        if word_count < 300:
            st.caption("Short transcript; questions may overlap.")
        submitted = st.form_submit_button(
            "Generate quiz", type="primary", icon=":material/auto_awesome:"
        )
    if submitted:
        create_quiz(text, num_questions, difficulty)


def show_attempt_history() -> None:
    """'Attempt 1 · Mix · 60%  →  Attempt 2 · Retry · 100%' for this video."""
    attempts = st.session_state.get("quiz_attempts", [])
    if len(attempts) < 2:
        return  # one attempt is already shown by the score card
    parts = [
        f":violet-badge[Attempt {n}] {a['label']} · **{a['score'] / a['total']:.0%}**"
        for n, a in enumerate(attempts, start=1)
    ]
    st.markdown(":material/history: " + "  →  ".join(parts))


def show_score(score: int, total: int) -> None:
    ratio = score / total
    if ratio >= 0.8:
        title, message, alert = "Excellent!", "You really know this video.", st.success
    elif ratio >= 0.5:
        title, message, alert = "Good job", "Review the explanations below to fill the gaps.", st.info
    else:
        title, message, alert = "Keep practising", "Rewatch the video or read the notes, then try again.", st.warning

    score_col, message_col = st.columns([1, 3], vertical_alignment="center")
    with score_col:
        st.metric("Your score", f"{score} / {total}", icon=":material/emoji_events:", border=True)
    with message_col:
        alert(f"{message} ({ratio:.0%})", title=title, icon=":material/grade:")

    # Celebrate once, on the run right after submitting (not on every rerun).
    if st.session_state.pop("quiz_celebrate", False) and ratio >= 0.8:
        st.balloons()


def show_quiz() -> None:
    quiz = st.session_state.quiz
    submitted = st.session_state.quiz_submitted
    questions = quiz.questions
    total = len(questions)

    score = sum(
        st.session_state.get(f"{ANSWER_PREFIX}{n}") == q.answer
        for n, q in enumerate(questions, start=1)
    )

    if submitted:
        show_score(score, total)
        show_attempt_history()
    else:
        # Live progress while answering: radios rerun the app on every click.
        answered = sum(
            st.session_state.get(f"{ANSWER_PREFIX}{n}") is not None for n in range(1, total + 1)
        )
        st.progress(answered / total, text=f"{answered} of {total} answered")

    for n, q in enumerate(questions, start=1):
        with st.container(border=True):
            # Level as a coloured badge WITH text, so it isn't colour-only.
            st.badge(q.difficulty, icon=LEVEL_ICONS[q.difficulty], color=LEVEL_COLORS[q.difficulty])
            st.markdown(f"**Q{n}. {md_safe(q.question)}**")
            choice = st.radio(
                f"Answer for question {n}",
                q.options,
                index=None,  # nothing pre-selected
                key=f"{ANSWER_PREFIX}{n}",  # the choice survives reruns via this key
                # ...and page switches: by default Streamlit forgets a widget's
                # value once it's off screen (e.g. while you're on the Chat page).
                persist_state="session",
                format_func=md_safe,
                label_visibility="collapsed",
                disabled=submitted,  # lock answers after submitting
            )
            if submitted:
                if choice == q.answer:
                    st.success("Correct!", icon=":material/check_circle:")
                else:
                    st.error(
                        f"Your answer: {md_safe(choice or 'No answer')}  \n"
                        f"Correct answer: {md_safe(q.answer)}",
                        icon=":material/cancel:",
                    )
                st.caption(f":material/lightbulb: {md_safe(q.explanation)}")

    with st.container(horizontal=True):
        if not submitted:
            submit_clicked = st.button(
                "Submit", key="quiz_submit", type="primary", icon=":material/send:"
            )
        else:
            submit_clicked = False
            if score < total:
                st.button(
                    f"Retry {total - score} mistake{'s' if total - score > 1 else ''}",
                    key="quiz_retry",
                    type="primary",
                    icon=":material/replay:",
                    on_click=retry_mistakes,
                )
        st.button("New quiz", key="quiz_new", icon=":material/refresh:", on_click=clear_quiz)

    if submit_clicked:
        missing = [
            f"Q{n}"
            for n in range(1, total + 1)
            if st.session_state.get(f"{ANSWER_PREFIX}{n}") is None
        ]
        if missing:
            st.warning(f"Please answer {', '.join(missing)} first.", icon=":material/warning:")
        else:
            st.session_state.quiz_submitted = True
            st.session_state.quiz_celebrate = True
            # History for this video survives "New quiz" (cleared only on a new video).
            st.session_state.setdefault("quiz_attempts", []).append(
                {"label": st.session_state.get("quiz_label", "Quiz"), "score": score, "total": total}
            )
            st.rerun()  # redraw with the score and answers


# =============================================================================
# Chat tab
# =============================================================================
def show_thinking(steps: list[str], seconds: float) -> None:
    """Replay a finished answer's graph steps as a collapsed toggle."""
    label = f"Thought for {seconds:.0f}s" if seconds >= 1 else "Thought for <1s"
    with st.status(label, type="compact", state="complete"):
        for step in steps:
            with st.status(step, type="step", state="complete"):
                pass


def show_message(message: dict) -> None:
    """Draw one stored chat message (and its steps and sources, for answers)."""
    avatar = USER_AVATAR if message["role"] == "user" else TUTOR_AVATAR
    with st.chat_message(message["role"], avatar=avatar):
        if message.get("steps"):
            show_thinking(message["steps"], message["seconds"])
        st.markdown(md_safe(message["content"]))
        if message.get("sources"):
            with st.expander("Sources", icon=":material/format_quote:"):
                for n, source in enumerate(message["sources"], start=1):
                    st.caption(f"Excerpt {n}")
                    st.markdown(md_safe(source))


def ask(question: str, text: str) -> None:
    """Answer one question, then save both messages in the chat history."""
    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(md_safe(question))

    # Build the vector store on the FIRST question only, so no embedding
    # calls are spent if the chat is never used. Saved -> reused afterwards.
    if "vector_store" not in st.session_state:
        try:
            with st.spinner("Indexing the transcript (first question only)..."):
                st.session_state.vector_store = build_vector_store(text)
        except Exception as error:  # nothing saved, so the next question retries
            st.error(f"Couldn't index the transcript: {error}", icon=":material/error:")
            return

    steps: list[str] = []
    timing = {"started": time.perf_counter(), "seconds": 0.0}
    result: dict = {}  # stream_answer fills in "answer" and "sources" at the end
    try:
        with st.chat_message("assistant", avatar=TUTOR_AVATAR):
            # The shimmering label is the "working" cue; each graph node adds
            # a step inside it as soon as that node finishes. (No `with`:
            # leaving a with-block would mark it complete too early.)
            thinking = st.status(":shimmer[Thinking]", type="compact")

            def on_step(node: str) -> None:
                steps.append(STEP_LABELS.get(node, node))
                thinking.status(steps[-1], type="step", state="complete")

            def typed_answer():
                """Pass tokens through; stop the "thinking" timer at the first one."""
                for n, piece in enumerate(
                    stream_answer(st.session_state.vector_store, question, result, on_step)
                ):
                    if n == 0:
                        timing["seconds"] = time.perf_counter() - timing["started"]
                        thinking.update(label=f"Thought for {timing['seconds']:.0f}s", state="complete")
                    yield md_safe(piece)

            # Typing effect: write_stream shows each piece as it arrives.
            st.write_stream(typed_answer(), cursor=":violet[▍]")
            thinking.update(state="complete")
    except Exception as error:  # the failed question is not added to history
        st.error(f"Couldn't answer: {error}\n\nPlease try again.", icon=":material/error:")
        return

    answer, sources, seconds = result["answer"], result["sources"], timing["seconds"]
    if is_not_covered(answer):
        sources = []  # the excerpts didn't help, so don't show them as "sources"

    st.session_state.chat_history.append({"role": "user", "content": question})
    st.session_state.chat_history.append(
        {"role": "assistant", "content": answer, "sources": sources,
         "steps": steps, "seconds": seconds}
    )
    st.rerun()  # redraw everything from history (answer + steps + sources)


def pick_suggestion() -> None:
    """on_change callback for the chips: turn the pick into a one-time question.

    Clearing the chip right away means a failed answer can't re-ask itself on
    every later rerun. (Callbacks may change a widget's own key.)
    """
    st.session_state.pending_question = st.session_state.chat_suggestion
    st.session_state.chat_suggestion = None


def show_chat(text: str) -> None:
    # History lives in session_state: it's only shown, never sent to the LLM
    # (each question is answered on its own - simple, no memory).
    history = st.session_state.setdefault("chat_history", [])

    # A clicked suggestion chip, handed over by pick_suggestion() (one-shot).
    question = st.session_state.pop("pending_question", None)
    if not history:
        with st.chat_message("assistant", avatar=TUTOR_AVATAR):
            st.markdown(
                "Hi! I've read this video's transcript. Ask me anything about it, "
                "or pick a suggestion below."
            )
        if question is None:  # hide the chips while a picked one is answered
            st.pills(
                "Suggested questions",
                CHAT_SUGGESTIONS,
                key="chat_suggestion",
                label_visibility="collapsed",
                on_change=pick_suggestion,
            )
    for message in history:
        show_message(message)

    typed = st.chat_input(
        "Ask a question about the video",
        key="chat_input",
        submit_mode="disable",  # no new question while one is being answered
    )
    question = typed or question
    if question:
        ask(question, text)


# =============================================================================
# Page layout
# =============================================================================
with st.sidebar:
    st.title("TubeTutor", anchor=False)
    st.caption("Your study buddy for YouTube videos.")

    # A form so that pressing Enter submits, and typing alone doesn't rerun.
    with st.form("link_form", border=False):
        url = st.text_input(
            "YouTube link",
            placeholder="https://www.youtube.com/watch?v=...",
        )
        submitted = st.form_submit_button(
            "Load video", type="primary", icon=":material/download:", width="stretch"
        )
    if submitted:
        load_video(url)

    if "video_info" in st.session_state:
        st.caption(f":material/play_circle: Now studying: **{md_safe(st.session_state.video_info['title'])}**")

    st.space("large")
    st.caption(":material/bolt: Powered by Gemini, LangChain and LangGraph")


transcript = st.session_state.get("transcript")
if transcript is None:
    show_welcome()
    st.stop()  # nothing more to show until a video is loaded

show_video_header(transcript)

notes_tab, quiz_tab, chat_tab = st.tabs(
    [":material/description: Notes", ":material/quiz: Quiz", ":material/forum: Chat"]
)
with notes_tab:
    # Generated only on click (saves API quota), and only once per video:
    # after that, every rerun just re-displays what's in session_state.
    if "notes_md" in st.session_state:
        show_notes()
    else:
        show_notes_intro(transcript)

with quiz_tab:
    if "quiz" in st.session_state:
        show_quiz()
    else:
        show_quiz_settings(transcript["text"], transcript["word_count"])

with chat_tab:
    show_chat(transcript["text"])
