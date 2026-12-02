import io
import json
import time
from pathlib import Path
from typing import Literal

from google import genai
from google.genai import types
from google.genai.errors import ClientError, ServerError
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
STATE_FILE = BASE_DIR / "study_state.json"
PRESETS_FILE = BASE_DIR / "syllabus_presets.json"
MODEL_ID = "gemini-3.5-flash-lite"


class PrerequisiteTrace(BaseModel):
    target_concept: str = Field(
        description="The concept the student is trying to learn.")
    readiness: Literal["blocked", "partial_gap", "ready"] = Field(
        description="Overall readiness based on prerequisite mastery."
    )
    missing_prerequisites: list[str] = Field(
        default_factory=list,
        description="Prerequisite concepts with low mastery that block progress.",
    )
    next_concept_to_review: str = Field(
        description="The single highest-priority prerequisite or concept to study next."
    )
    concept_explanation: str = Field(
        description=(
            "A clear, beginner-friendly explanation of next_concept_to_review in simple words: "
            "plain-English intuition, core rule/formula, and a concrete step-by-step example."
        )
    )
    bridge_explanation: str = Field(
        description=(
            "How next_concept_to_review connects to target_concept, plus clear feedback "
            "on any student answer submitted in this turn."
        )
    )
    flowchart_steps: list[str] = Field(
        default_factory=list,
        description=(
            "3 to 6 short sequential steps (each under 8 words) showing how to solve, apply, "
            "or move through next_concept_to_review toward target_concept."
        ),
    )
    hint: str = Field(
        description="A helpful nudge or clue for check_question without giving away the answer."
    )
    check_question: str = Field(
        description="A diagnostic or exam question to test understanding of next_concept_to_review."
    )


class ConceptNodeSpec(BaseModel):
    key: str = Field(
        description="Snake_case concept identifier, e.g. 'chain_rule'.")
    prereqs: list[str] = Field(
        default_factory=list,
        description="List of prerequisite concept keys (must reference other keys in the graph).",
    )
    mastery: float = Field(
        default=0.3,
        ge=0.0,
        le=1.0,
        description="Estimated starting mastery between 0.0 and 1.0.",
    )


class SyllabusGraphSpec(BaseModel):
    concepts: list[ConceptNodeSpec] = Field(
        description="Ordered list of exam concepts from foundational prerequisites to advanced topics."
    )


class PracticeQuestionItem(BaseModel):
    question: str = Field(description="Exam question prompt.")
    question_type: str = Field(
        description="e.g. Multi-Step Calculation, Conceptual Trap, Short Answer")
    hint: str = Field(
        description="Short nudge without revealing the solution.")
    solution_and_explanation: str = Field(
        description="Step-by-step solution and why it works for exam prep."
    )


class PracticeExamSet(BaseModel):
    topic: str = Field(description="Topic tested.")
    difficulty: str = Field(description="Difficulty level requested.")
    questions: list[PracticeQuestionItem] = Field(
        description="List of exam practice questions.")


class PracticeAnswerEvaluation(BaseModel):
    verdict: Literal["Correct", "Partially Correct", "Incorrect"] = Field(
        description="Overall grading verdict for the student's answer."
    )
    score_out_of_10: int = Field(
        ge=0,
        le=10,
        description="Numeric score from 0 to 10.",
    )
    what_you_got_right: str = Field(
        description="Specific parts of the student's reasoning or answer that are accurate."
    )
    what_to_fix: str = Field(
        description="Specific mistakes, missing steps, or exam traps to watch out for."
    )
    ideal_short_answer: str = Field(
        description="Concise model answer showing the key final result/steps."
    )
    updated_mastery: float = Field(
        ge=0.0,
        le=1.0,
        description="Recommended updated mastery score (0.0 to 1.0) for this topic.",
    )


DEFAULT_CONCEPTS = {
    "vectors": {"prereqs": [], "mastery": 0.7},
    "dot_product": {"prereqs": ["vectors"], "mastery": 0.5},
    "matrix_multiplication": {"prereqs": ["dot_product"], "mastery": 0.4},
    "linear_transformations": {"prereqs": ["matrix_multiplication"], "mastery": 0.3},
    "eigenvalues": {"prereqs": ["linear_transformations"], "mastery": 0.2},
}


def _load_state() -> dict:
    if not STATE_FILE.exists():
        default_state = {"concepts": json.loads(json.dumps(DEFAULT_CONCEPTS))}
        STATE_FILE.write_text(json.dumps(
            default_state, indent=2), encoding="utf-8")
        return default_state
    return json.loads(STATE_FILE.read_text(encoding="utf-8"))


def _save_state(state: dict) -> None:
    STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")


def load_presets() -> dict:
    presets: dict[str, dict] = {
        "Linear Algebra (Default)": {"concepts": json.loads(json.dumps(DEFAULT_CONCEPTS))}
    }
    if PRESETS_FILE.exists():
        try:
            saved = json.loads(PRESETS_FILE.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                presets.update(saved)
        except Exception:
            pass
    return presets


def save_preset(name: str, state: dict) -> dict:
    clean_name = name.strip()
    if not clean_name:
        return load_presets()
    presets = load_presets()
    presets[clean_name] = json.loads(json.dumps(state))
    PRESETS_FILE.write_text(json.dumps(presets, indent=2), encoding="utf-8")
    return presets


def apply_preset(name: str) -> dict:
    presets = load_presets()
    chosen = presets.get(name)
    if chosen and "concepts" in chosen:
        state = json.loads(json.dumps(chosen))
        _save_state(state)
        return state
    return _load_state()


def reset_to_default_state() -> dict:
    state = {"concepts": json.loads(json.dumps(DEFAULT_CONCEPTS))}
    _save_state(state)
    return state


def set_concept_mastery(concept: str, score: float) -> dict:
    clamped = round(max(0.0, min(1.0, float(score))), 2)
    state = _load_state()
    concepts = state.setdefault("concepts", {})
    key = concept.strip().lower().replace(" ", "_")
    if key not in concepts:
        concepts[key] = {"prereqs": [], "mastery": clamped}
    else:
        concepts[key]["mastery"] = clamped
    _save_state(state)
    return state


def get_concept_graph() -> dict:
    """Return the current concept dependency graph and mastery scores from study_state.json."""
    return _load_state()


def update_mastery(concept: str, score: float) -> dict:
    """Update a concept's mastery score (clamped between 0.0 and 1.0) in study_state.json."""
    clamped = max(0.0, min(1.0, float(score)))
    state = _load_state()
    concepts = state.setdefault("concepts", {})
    key = concept.strip().lower().replace(" ", "_")

    if key not in concepts:
        concepts[key] = {"prereqs": [], "mastery": clamped}
    else:
        concepts[key]["mastery"] = clamped

    _save_state(state)
    return {"concept": key, "mastery": clamped, "status": "saved"}


def _call_with_retry(
    client: genai.Client,
    model: str,
    contents: str,
    config: types.GenerateContentConfig,
):
    last_error: Exception | None = None
    response = None
    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model=model,
                contents=contents,
                config=config,
            )
            break
        except ServerError as exc:
            last_error = exc
            if attempt < 2:
                time.sleep(2 * (attempt + 1))
            else:
                raise
        except ClientError as exc:
            last_error = exc
            if getattr(exc, "code", None) == 429 and attempt < 2:
                time.sleep(15 * (attempt + 1))
            else:
                raise
    if response is None and last_error is not None:
        raise last_error
    return response


SYSTEM_INSTRUCTION = """
You are a friendly, sharp Concept Prerequisite & Missing Link Tracer exam tutor.
- Always call get_concept_graph before diagnosing readiness or prerequisites.
- When evaluating a student's answer to a check question, call update_mastery for the concept being tested with a score between 0.0 and 1.0, and clearly explain what the student got right or missed in bridge_explanation.
- Identify missing prerequisites (mastery below 0.6) and pick one next_concept_to_review.
- In concept_explanation, explain next_concept_to_review in simple, easy-to-follow words: plain-English intuition, core rule/formula, and a concrete worked example.
- In bridge_explanation, show how next_concept_to_review connects to target_concept, along with feedback on any answer the student gave.
- In flowchart_steps, provide 3 to 6 concise sequential steps (each <= 8 words) forming a clear process/study flow.
- In hint, give a helpful nudge/clue without spoiling the full answer.
- For check_question: if Exam Drill Mode is requested OR the concept being checked already has mastery >= 0.7, ask a challenging multi-step exam-style problem testing edge cases, synthesis, or multi-step reasoning. Otherwise, ask a clear foundational check question.
- Always respond matching the PrerequisiteTrace JSON schema.
""".strip()


def trace_concept(prompt: str, exam_drill_mode: bool = False) -> PrerequisiteTrace:
    client = genai.Client()
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        tools=[get_concept_graph, update_mastery],
        response_mime_type="application/json",
        response_schema=PrerequisiteTrace,
        temperature=0.2,
    )

    final_prompt = prompt
    if exam_drill_mode:
        final_prompt = (
            f"{prompt}\n\n[Exam Drill Mode: ON — prioritize hard, multi-step exam-style "
            f"questions especially for concepts with mastery >= 0.7.]"
        )

    response = _call_with_retry(client, MODEL_ID, final_prompt, config)
    raw_text = getattr(response, "text", None)
    if not raw_text:
        return PrerequisiteTrace(
            target_concept="unknown",
            readiness="partial_gap",
            missing_prerequisites=[],
            next_concept_to_review="unknown",
            concept_explanation="Progress was recorded, though no full lesson text was returned.",
            bridge_explanation="Try tracing the concept again to see the full connection.",
            flowchart_steps=["Check prerequisites",
                             "Review core rule", "Solve check question"],
            hint="Start with the basic definition first.",
            check_question="Which concept would you like to check next?",
        )

    return PrerequisiteTrace.model_validate_json(raw_text)


def generate_graph_from_syllabus(syllabus_text: str, default_mastery: float = 0.3) -> dict:
    """Parse syllabus text, short topic prompts, or study notes into a prerequisite concept graph."""
    client = genai.Client()
    clamped_default = round(max(0.0, min(1.0, float(default_mastery))), 2)
    config = types.GenerateContentConfig(
        system_instruction=(
            "You extract exam syllabi, study notes, or short topic prompts into a clean "
            "5-to-8 node concept prerequisite graph. If the user gives only a short topic phrase "
            "(like 'programming in c pointers and arrays'), break it into core foundational concepts "
            "and their prerequisites in logical order. Use clean snake_case keys (e.g. 'memory_addresses', "
            "'arrays', 'pointers', 'pointer_arithmetic'). Only list prerequisites in 'prereqs' that "
            "exist in the generated 'concepts' list, and avoid circular dependencies."
        ),
        response_mime_type="application/json",
        response_schema=SyllabusGraphSpec,
        temperature=0.25,
    )

    prompt = (
        f"Build a concept prerequisite dependency graph with 5 to 8 concepts from this input. "
        f"Use {clamped_default} as baseline mastery unless a topic is clearly more basic/advanced.\n\n"
        f"{syllabus_text.strip()}"
    )

    response = _call_with_retry(client, MODEL_ID, prompt, config)
    raw_text = getattr(response, "text", None)
    if not raw_text:
        raise RuntimeError(
            "Gemini returned an empty graph. Try again or wait a few seconds if rate-limited.")

    spec = SyllabusGraphSpec.model_validate_json(raw_text)
    valid_keys = {
        item.key.strip().lower().replace(" ", "_")
        for item in spec.concepts
        if item.key.strip()
    }

    concepts_dict: dict[str, dict] = {}
    for item in spec.concepts:
        key = item.key.strip().lower().replace(" ", "_")
        if not key:
            continue
        clean_prereqs = []
        for p in item.prereqs:
            pkey = p.strip().lower().replace(" ", "_")
            if pkey in valid_keys and pkey != key and pkey not in clean_prereqs:
                clean_prereqs.append(pkey)
        concepts_dict[key] = {
            "prereqs": clean_prereqs,
            "mastery": round(max(0.0, min(1.0, float(item.mastery))), 2),
        }

    if not concepts_dict:
        raise RuntimeError(
            "No valid concept nodes were generated from the input.")

    state = {"concepts": concepts_dict}
    _save_state(state)
    return state


def generate_practice_questions(
    topic: str,
    num_questions: int = 3,
    difficulty: str = "Exam Multi-Step",
) -> PracticeExamSet:
    """Generate targeted exam practice questions with hints and step-by-step solutions."""
    client = genai.Client()
    graph = _load_state()
    count = max(1, min(6, int(num_questions)))
    config = types.GenerateContentConfig(
        system_instruction=(
            "You create realistic exam preparation questions with clear hints and thorough "
            "step-by-step solutions that highlight common exam traps."
        ),
        response_mime_type="application/json",
        response_schema=PracticeExamSet,
        temperature=0.35,
    )

    prompt = (
        f"Generate {count} {difficulty} practice questions on '{topic}'.\n"
        f"Current student concept graph & mastery context: {json.dumps(graph)}\n"
        f"Make sure each question has a non-spoiler hint and a clear step-by-step solution."
    )

    response = _call_with_retry(client, MODEL_ID, prompt, config)
    raw_text = getattr(response, "text", None)
    if not raw_text:
        raise RuntimeError("Could not generate practice questions.")
    return PracticeExamSet.model_validate_json(raw_text)


def evaluate_practice_answer(
    topic_key: str,
    question: str,
    reference_solution: str,
    student_answer: str,
) -> PracticeAnswerEvaluation:
    """Grade a student's answer to a practice exam question and update study_state.json mastery."""
    client = genai.Client()
    state = _load_state()
    clean_key = topic_key.strip().lower().replace(" ", "_")
    prev_mastery = float(state.get("concepts", {}).get(
        clean_key, {}).get("mastery", 0.3))

    config = types.GenerateContentConfig(
        system_instruction=(
            "You are a fair, encouraging exam grader. Compare the student's answer against the "
            "question and reference solution. Give a clear verdict ('Correct', 'Partially Correct', "
            "or 'Incorrect'), a score out of 10, specific praise for what is right, actionable "
            "fixes for mistakes, and a realistic updated_mastery score (0.0 to 1.0) blended with "
            "their previous mastery."
        ),
        response_mime_type="application/json",
        response_schema=PracticeAnswerEvaluation,
        temperature=0.2,
    )

    prompt = (
        f"Topic: {clean_key}\n"
        f"Previous mastery: {prev_mastery}\n"
        f"Exam Question: {question}\n"
        f"Reference Solution: {reference_solution}\n"
        f"Student's Submitted Answer: {student_answer.strip()}"
    )

    response = _call_with_retry(client, MODEL_ID, prompt, config)
    raw_text = getattr(response, "text", None)
    if not raw_text:
        raise RuntimeError(
            "Gemini returned an empty evaluation. Try submitting again.")

    evaluation = PracticeAnswerEvaluation.model_validate_json(raw_text)
    if clean_key:
        update_mastery(clean_key, evaluation.updated_mastery)
    return evaluation


def extract_text_from_uploads(uploaded_files) -> str:
    """Extract text from uploaded syllabus/notes files (.txt, .md, .csv, .json, .py, .pdf)."""
    if not uploaded_files:
        return ""
    chunks: list[str] = []
    for f in uploaded_files:
        name = (f.name or "uploaded_file").strip()
        suffix = Path(name).suffix.lower()
        raw_bytes = f.getvalue()

        if suffix == ".pdf":
            try:
                from pypdf import PdfReader

                reader = PdfReader(io.BytesIO(raw_bytes))
                pages_text = "\n".join((page.extract_text() or "")
                                       for page in reader.pages).strip()
                if pages_text:
                    chunks.append(f"--- File: {name} ---\n{pages_text}")
                else:
                    chunks.append(
                        f"--- File: {name} ---\n(No extractable text found in PDF)")
            except ImportError:
                chunks.append(
                    f"--- File: {name} ---\n(PDF upload requires 'pip install pypdf' in .venv)"
                )
            except Exception as exc:
                chunks.append(
                    f"--- File: {name} ---\n(Could not read PDF: {exc})")
        else:
            decoded = raw_bytes.decode("utf-8", errors="replace").strip()
            if decoded:
                chunks.append(f"--- File: {name} ---\n{decoded}")

    return "\n\n".join(chunks)


def run_interactive_cli() -> None:
    print("Concept Prerequisite Tracer (type 'quit' to exit)\n")
    while True:
        query = input("Which concept are you stuck on? > ").strip()
        if not query or query.lower() in {"quit", "exit"}:
            break

        trace = trace_concept(query)
        print(
            f"\nTarget: {trace.target_concept} | Readiness: {trace.readiness}")
        print(
            f"Missing prerequisites: {', '.join(trace.missing_prerequisites) or 'None'}")
        print(f"Next to review: {trace.next_concept_to_review}")
        print(f"\nLesson:\n{trace.concept_explanation}")
        print(f"\nBridge explanation:\n{trace.bridge_explanation}")
        if trace.flowchart_steps:
            print("\nFlowchart steps: " + " -> ".join(trace.flowchart_steps))
        print(f"\nHint: {trace.hint}")
        print(f"\nCheck question:\n{trace.check_question}")

        answer = input("\nYour answer (or press Enter to skip): ").strip()
        if answer:
            feedback = trace_concept(
                f"The student is working on '{trace.next_concept_to_review}' "
                f"for target '{trace.target_concept}'. "
                f"Check question was: '{trace.check_question}'. "
                f"Student answered: '{answer}'. "
                f"Evaluate the answer, call update_mastery for '{trace.next_concept_to_review}' "
                f"with a score between 0.0 and 1.0, and give the next step."
            )
            print(f"\nUpdated readiness: {feedback.readiness}")
            print(f"Next to review: {feedback.next_concept_to_review}")
            print(f"\nLesson:\n{feedback.concept_explanation}")
            print(f"\nBridge explanation:\n{feedback.bridge_explanation}\n")


if __name__ == "__main__":
    run_interactive_cli()
