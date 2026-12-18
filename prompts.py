"""Every prompt template in one place.

Keeping prompts out of the logic files means you can tweak wording here
without touching any code. {transcript} and {notes} are filled in at run time.
"""

from langchain_core.prompts import ChatPromptTemplate

# Rules shared by every notes prompt. The transcript can be Hindi/Hinglish,
# but the notes are always English - and in Latin letters only, because the
# PDF fonts can't draw Devanagari.
_LANGUAGE_RULES = """\
- The transcript may be in English, Hindi or Hinglish. ALWAYS write in clear English.
- Never use Devanagari script. Write Hindi terms in English letters (e.g. "dharma").
- Output plain Markdown only, not wrapped in a code block."""

# What goes in and what stays out. The video is the ONLY source.
_CONTENT_RULES = """\
- Stick to the video only. Do not add topics or facts that the video does not teach.
- Cover EVERY topic taught in the video, in the same order as the video, right up to
  the end of the transcript. The notes must be detailed enough to learn the whole topic
  from them alone: explain each point fully instead of compressing it into a few words.
- Include every worked example, demo and program the video builds, especially the
  bigger ones near the end. Never drop the last part of the video.
- The transcript is auto-generated, so tech names may be misspelled (e.g. "lang chain",
  "pie torch"). Write them with their correct names (LangChain, PyTorch).
- Leave out what does not help learning: recaps of previous lectures (keep at most one
  short line if it is truly needed to understand this one), introductions,
  announcements, ads and promotions, requests to like/subscribe/follow, the outro,
  repeated explanations, filler talk and unrelated chat.
- When unsure whether something helps learning, keep it.
- Code: if the speaker writes, shows or explains code, put it right below the topic it
  belongs to, in a ``` code block with its language (e.g. ```python). Rebuild it as
  faithfully as the transcript allows; never invent code the video doesn't show.
  Skip import lines and setup boilerplate; if an imported class matters, just name it in
  the text. Write 1-2 lines before the code saying what it does, and if the video shows
  its output, add a short output block below it. For very long code, show only the
  important part."""

# How to write. Box labels carry words, not just emoji, because the PDF draws
# emoji without color.
_STYLE_RULES = """\
- Use simple English and proper definitions. No heavy or fancy words. The reader is a
  beginner: explain any technical word in one easy line the first time it appears.
- Use a table for every comparison. Show processes as simple flows with arrows
  (A -> B -> C) or small text diagrams inside a ``` code block, using only keyboard
  characters (+ - | > < v ^ [ ]), never box-drawing symbols like │ or ▼.
- Never use LaTeX or $...$ math. Write formulas in plain text, e.g. `a = w1*x1 + b`.
- No big walls of text: short paragraphs and bullets, bold key terms, no repeated points."""

# The exact shape of the final notes. Used by the short-video prompt and the
# combine prompt, so both paths produce identical structure. It MUST start
# with a single "# " title: the PDF builder needs a level-1 heading first.
_NOTES_FORMAT = """\
# <lecture name: a short, clear title for this video>
**Subject:** <the subject or course this lecture belongs to>

## 1. <first topic, in video order>
**What it is:** <a proper, simple definition>

**Why it is needed:** <the problem it solves>

**How it works:** <steps, bullets, a flow with arrows or a small diagram>

**Example:** <a concrete example from the video; code goes here when the video has it>

### 1.1 <sub-topic, when a topic has parts>
(... same idea: what / why / how / example, as far as it applies ...)

## 2. <next topic>
(... and so on for every topic in the video ...)

## Quick revision sheet
<fits on ONE page: the key definitions, steps, comparisons and facts as compact
bullets and tables>

## Advanced and Interview Questions
<about ONE page, advanced questions only. Group them under these bold labels and
skip any group that doesn't fit a small topic:
**Conceptual questions** (explain, define, difference between)
**Follow-up questions** (the "why" or "what if" an interviewer asks next)
**Scenario-based questions** (a small real situation and how to solve it)
**Common interview and exam questions**
Write each as "- **Q:** ... **A:** ..." with a short, clear answer. Put "(Advanced)"
after the harder questions.>

Format rules:
- Number topics "## 1.", "## 2." and sub-topics "### 1.1", "### 1.2". Only the title uses "# ".
- Leave out any What/Why/How/Example label that doesn't apply to a topic; never pad.
- Use small boxes throughout the notes (usually 1-2 per main topic) for the points a
  learner must not miss, as quote blocks starting with one of these labels:
  > 📝 **Note:** ...    > 💡 **Tip:** ...    > ⚠️ **Warning:** ...
  > ➕ **Extra:** ...   > 🔑 **Key Point:** ...
  ("Extra" is extra detail FROM THE VIDEO, never outside facts.)
- No table of contents, no "Common Mistakes" section, no overview or summary section."""


# --- Short video: whole transcript -> finished notes in one call ----------
NOTES_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a good teacher and a careful note maker. You turn a lecture "
            "video's transcript into detailed study notes that a beginner can learn "
            "the whole topic from.\n\n"
            "Rules:\n" + _LANGUAGE_RULES + "\n" + _CONTENT_RULES + "\n" + _STYLE_RULES,
        ),
        (
            "human",
            "Write detailed study notes for this lecture transcript, using exactly "
            "this format:\n\n" + _NOTES_FORMAT + "\n\n"
            "Before you finish, check: every topic in the transcript is covered; every "
            "code snippet is under the right topic; there are no imports, promotions or "
            "previous-lecture recaps; every question has an answer; the language is "
            "simple everywhere.\n\nTranscript:\n{transcript}",
        ),
    ]
)


# --- Long video, step 1: notes for ONE part ------------------------------
# Only detailed topic notes here: the title, numbering, revision sheet and
# interview questions need the whole video, so the combine step does those.
CHUNK_NOTES_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a good teacher and a careful note maker. You will receive one part "
            "of a longer lecture transcript.\n\n"
            "Rules:\n" + _LANGUAGE_RULES + "\n" + _CONTENT_RULES + "\n" + _STYLE_RULES,
        ),
        (
            "human",
            "This is part {part} of {total} of the transcript.\n"
            "Write detailed notes for THIS PART ONLY, in the order topics appear.\n"
            "- Use a '### <topic>' heading for each topic. Under it give what it is, why "
            "it is needed, how it works and an example, as far as the video covers them.\n"
            "- Keep every definition, step, example, number, comparison and code snippet.\n"
            "- Do not write a title, revision sheet or questions; that is done later for "
            "the whole video.\n\n"
            "Transcript part:\n{transcript}",
        ),
    ]
)


# --- Quiz: transcript -> structured multiple-choice questions -------------
# The exact counts per level are computed in Python and passed in, so the
# model never has to do arithmetic. {retry_feedback} is empty on the first
# attempt and lists the validator's complaints on the retry.
QUIZ_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an expert teacher who writes fair multiple-choice quizzes "
            "about a video, based on its transcript.\n\nRules:\n"
            "- The transcript may be in English, Hindi or Hinglish. ALWAYS write in clear English.\n"
            "- Never use Devanagari script. Write Hindi terms in English letters.\n"
            "- Ask ONLY about information in the transcript.\n"
            "- Each question has exactly 4 different options and exactly ONE correct answer.\n"
            "- The 'answer' field must be copied character-for-character from one of the options.\n"
            "- Wrong options must be plausible, not obviously silly.\n"
            "- Don't use 'All of the above' or 'None of the above'.\n"
            "- The explanation is ONE short sentence saying why the answer is correct.\n"
            "- Levels: Easy = a fact stated directly in the video; "
            "Medium = understanding or connecting ideas; "
            "Hard = applying or reasoning about the ideas.",
        ),
        (
            "human",
            "Write exactly {num_questions} questions: {level_plan}.\n"
            "Tag each question's 'difficulty' with its level.\n"
            "{retry_feedback}\n"
            "Transcript:\n{transcript}",
        ),
    ]
)


# --- Long video, step 2: merge part-notes into the final notes ------------
COMBINE_NOTES_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a good teacher and a careful note maker who edits notes into "
            "detailed study notes that a beginner can learn the whole topic from.\n\n"
            "Rules:\n" + _LANGUAGE_RULES + "\n" + _CONTENT_RULES + "\n" + _STYLE_RULES,
        ),
        (
            "human",
            "Below are notes written separately for consecutive parts of one lecture, "
            "in order. Turn them into ONE set of study notes.\n"
            "- Keep the topics in the same order as the video.\n"
            "- Merge topics that continue across parts; remove repetition.\n"
            "- Keep all the details and code; don't shorten it to a summary.\n\n"
            "Use exactly this format:\n\n"
            + _NOTES_FORMAT
            + "\n\nBefore you finish, check: every topic from the parts is covered; every "
            "code snippet is under the right topic; every question has an answer; the "
            "language is simple everywhere.\n\n"
            "Notes for each part:\n{notes}",
        ),
    ]
)


# --- Chat (RAG): answer from the retrieved transcript chunks only ----------
# This exact sentence is also checked in chat.py, so keep the two in sync.
NOT_COVERED = "This isn't covered in the video."

CHAT_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You answer questions about a video using ONLY the transcript excerpts "
            "provided.\n\nRules:\n"
            "- Use only the excerpts. Never use outside knowledge, even if you know the answer.\n"
            f'- If the excerpts don\'t contain the answer, reply with exactly: "{NOT_COVERED}"\n'
            "- The question may be in English, Hindi or Hinglish. ALWAYS answer in clear English.\n"
            "- The excerpts may be in Hindi. Never use Devanagari script in your answer.\n"
            "- Be concise: a few sentences, or short bullet points for lists.",
        ),
        (
            "human",
            "Transcript excerpts:\n{context}\n\nQuestion: {question}",
        ),
    ]
)
