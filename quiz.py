"""Quiz: Pydantic schema + a small LangGraph that generates, checks and retries.

Graph:  START -> generate -> validate -> (valid? END : retry once -> generate)

No Streamlit here; the UI follows along through `on_progress`.
"""

import random
from collections import Counter
from typing import Callable, Literal, Optional, TypedDict

from langchain_core.exceptions import OutputParserException
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field, ValidationError

from config import get_llm
from prompts import QUIZ_PROMPT

LEVELS = ["Easy", "Medium", "Hard"]
MAX_ATTEMPTS = 2  # the first try + one retry


# --- Structured output schema -------------------------------------------
# Gemini is forced to return JSON in exactly this shape, and LangChain turns
# it into these objects. The descriptions are sent to the model as hints.
# We deliberately don't enforce "exactly 4 options" here: a broken quiz
# should reach the validate node (which can retry), not crash on parsing.
class Question(BaseModel):
    question: str = Field(description="The question text.")
    options: list[str] = Field(description="Exactly 4 different answer options.")
    answer: str = Field(description="The correct option, copied exactly from `options`.")
    explanation: str = Field(description="One short sentence on why the answer is correct.")
    difficulty: Literal["Easy", "Medium", "Hard"] = Field(description="The question's level.")


class Quiz(BaseModel):
    questions: list[Question]


# --- Graph state ----------------------------------------------------------
# One shared dictionary. Each node returns only the keys it changes, and
# LangGraph merges them into the state.
class QuizState(TypedDict):
    transcript: str
    num_questions: int
    level_counts: dict[str, int]  # e.g. {"Easy": 3, "Medium": 4, "Hard": 3}
    quiz: Optional[Quiz]
    errors: list[str]  # problems found by validate (empty = valid)
    attempts: int


def plan_levels(num_questions: int, difficulty: str) -> dict[str, int]:
    """How many questions per level. Done in Python so the LLM needn't count.

    Mix: split equally; leftovers go to Medium first, then Easy.
    10 -> Easy 3, Medium 4, Hard 3.   5 -> Easy 2, Medium 2, Hard 1.
    """
    if difficulty != "Mix":
        return {difficulty: num_questions}
    base, extra = divmod(num_questions, 3)
    counts = {level: base for level in LEVELS}
    for level in ["Medium", "Easy"][:extra]:
        counts[level] += 1
    return counts


def _describe(counts: dict[str, int]) -> str:
    """{"Easy": 2, "Medium": 2, "Hard": 1} -> '2 Easy, 2 Medium, 1 Hard'"""
    return ", ".join(f"{count} {level}" for level, count in counts.items() if count)


def _normalize(text: str) -> str:
    """For comparisons: ignore case and extra spaces."""
    return " ".join(text.split()).lower()


# --- Nodes ----------------------------------------------------------------
def generate_node(state: QuizState) -> dict:
    """Ask Gemini for a quiz. On a retry, include the problems to fix."""
    retry_feedback = ""
    if state["errors"]:
        problems = "\n".join(f"- {error}" for error in state["errors"])
        retry_feedback = f"\nYour previous attempt had these problems. Fix them:\n{problems}\n"

    chain = QUIZ_PROMPT | get_llm().with_structured_output(Quiz)
    try:
        quiz = chain.invoke(
            {
                "num_questions": state["num_questions"],
                "level_plan": _describe(state["level_counts"]),
                "retry_feedback": retry_feedback,
                "transcript": state["transcript"],
            }
        )
    except (OutputParserException, ValidationError):
        # The model's JSON didn't fit the schema. Treat it like an invalid quiz
        # so validate reports it and the graph can retry. (API/network errors
        # are NOT caught here - they go straight up to the UI.)
        quiz = None
    return {"quiz": quiz, "attempts": state["attempts"] + 1}


def validate_node(state: QuizState) -> dict:
    """Check the quiz and list every problem found (empty list = valid)."""
    quiz = state["quiz"]
    if quiz is None:
        return {"errors": ["The response was not valid quiz data. Follow the schema exactly."]}

    errors = []
    questions = quiz.questions

    # Check 1: the right number of questions.
    if len(questions) != state["num_questions"]:
        errors.append(f"Expected {state['num_questions']} questions but got {len(questions)}.")

    for number, q in enumerate(questions, start=1):
        options = [_normalize(option) for option in q.options]
        # Check 2: exactly 4 options, all different.
        if len(options) != 4:
            errors.append(f"Question {number} has {len(options)} options instead of 4.")
        if len(set(options)) != len(options):
            errors.append(f"Question {number} has duplicate options.")
        # Check 3: the answer is one of the options.
        if _normalize(q.answer) not in options:
            errors.append(f"Question {number}'s answer doesn't match any of its options.")

    # Extra check (Mix only): the level tags match the plan.
    if len(state["level_counts"]) > 1:
        actual = Counter(q.difficulty for q in questions)
        expected = state["level_counts"]
        if any(actual.get(level, 0) != count for level, count in expected.items()):
            errors.append(
                f"Expected levels {_describe(expected)} but got {_describe(dict(actual))}."
            )

    return {"errors": errors}


def route_after_validate(state: QuizState) -> str:
    """Conditional edge: where to go after validate."""
    if not state["errors"]:
        return END  # valid quiz
    if state["attempts"] < MAX_ATTEMPTS:
        return "generate"  # retry once
    return END  # still invalid after the retry: give up (caller sees the errors)


def build_quiz_graph():
    graph = StateGraph(QuizState)
    graph.add_node("generate", generate_node)
    graph.add_node("validate", validate_node)
    graph.add_edge(START, "generate")
    graph.add_edge("generate", "validate")
    # The list names every place route_after_validate may send us.
    graph.add_conditional_edges("validate", route_after_validate, ["generate", END])
    return graph.compile()


# Compiled once when the module is imported; it holds no per-user data.
QUIZ_GRAPH = build_quiz_graph()


# --- Public entry point -----------------------------------------------------
def _finalize(quiz: Quiz, difficulty: str) -> Quiz:
    """Small clean-ups done in code, after the quiz passed validation."""
    for q in quiz.questions:
        # Use the option's exact text as the answer (validate matched loosely),
        # so the UI can compare the user's choice with ==.
        q.answer = next(o for o in q.options if _normalize(o) == _normalize(q.answer))
        if difficulty != "Mix":
            q.difficulty = difficulty  # single level: every question has it
        # LLMs put the right answer first too often; shuffling fixes that.
        # Safe because the answer is stored as text, not as a position.
        random.shuffle(q.options)
    return quiz


def generate_quiz(
    transcript: str,
    num_questions: int,
    difficulty: str,
    on_progress: Callable[[str, float], None] = lambda message, fraction: None,
) -> Quiz:
    """Run the graph and return a valid quiz, or raise ValueError listing the problems."""
    level_counts = plan_levels(num_questions, difficulty)
    state: QuizState = {
        "transcript": transcript,
        "num_questions": num_questions,
        "level_counts": level_counts,
        "quiz": None,
        "errors": [],
        "attempts": 0,
    }

    on_progress(f"Writing {num_questions} questions ({_describe(level_counts)})...", 0.1)
    # stream(..., "updates") yields {node_name: changes} after each node runs,
    # which lets us report progress and keep our own copy of the final state.
    for update in QUIZ_GRAPH.stream(state, stream_mode="updates"):
        for node, changes in update.items():
            state.update(changes)
            if node == "generate":
                on_progress("Checking the questions...", 0.8)
            elif node == "validate" and state["errors"] and state["attempts"] < MAX_ATTEMPTS:
                on_progress(f"Found {len(state['errors'])} problem(s), retrying once...", 0.4)

    if state["errors"]:
        raise ValueError("Couldn't create a valid quiz. Problems: " + " ".join(state["errors"]))

    on_progress("Quiz ready.", 1.0)
    return _finalize(state["quiz"], difficulty)
