import json
from datetime import datetime
from pathlib import Path

import streamlit as st
from tracer import (
    apply_preset,
    evaluate_practice_answer,
    extract_text_from_uploads,
    generate_graph_from_syllabus,
    generate_practice_questions,
    load_presets,
    reset_to_default_state,
    save_preset,
    set_concept_mastery,
    trace_concept,
)

STATE_FILE = Path(__file__).resolve().parent / "study_state.json"

st.set_page_config(
    page_title="Exam Concept & Prerequisite Studio",
    page_icon="🧠",
    layout="wide",
)

st.markdown(
    """
    <style>
        .main .block-container {
            padding-top: 1.6rem;
            padding-bottom: 3rem;
            max-width: 1180px;
        }
        .hero-banner {
            background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 50%, #db2777 100%);
            padding: 1.5rem 1.8rem;
            border-radius: 16px;
            color: #ffffff;
            margin-bottom: 1.3rem;
            box-shadow: 0 10px 25px rgba(79, 70, 229, 0.25);
        }
        .hero-banner h1 {
            color: #ffffff;
            margin: 0 0 0.35rem 0;
            font-size: 2rem;
        }
        .hero-banner p {
            color: rgba(255, 255, 255, 0.93);
            margin: 0;
            font-size: 1rem;
        }
        .lesson-card {
            background: linear-gradient(180deg, rgba(59, 130, 246, 0.13) 0%, rgba(139, 92, 246, 0.08) 100%);
            border-left: 5px solid #6366f1;
            border-radius: 12px;
            padding: 1rem 1.3rem;
            margin: 0.8rem 0 0.4rem 0;
        }
        .bridge-card {
            background: linear-gradient(180deg, rgba(16, 185, 129, 0.13) 0%, rgba(6, 182, 212, 0.08) 100%);
            border-left: 5px solid #10b981;
            border-radius: 12px;
            padding: 1rem 1.3rem;
            margin: 0.8rem 0 0.4rem 0;
        }
        .flow-card {
            background: linear-gradient(180deg, rgba(14, 165, 233, 0.13) 0%, rgba(99, 102, 241, 0.08) 100%);
            border-left: 5px solid #0ea5e9;
            border-radius: 12px;
            padding: 1rem 1.3rem;
            margin: 0.8rem 0 0.4rem 0;
        }
        .question-card {
            background: linear-gradient(180deg, rgba(245, 158, 11, 0.15) 0%, rgba(249, 115, 22, 0.08) 100%);
            border-left: 5px solid #f59e0b;
            border-radius: 12px;
            padding: 1rem 1.3rem;
            margin: 0.8rem 0 0.4rem 0;
        }
        .badge {
            display: inline-block;
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.85rem;
        }
        .badge-blocked {
            background-color: rgba(239, 68, 68, 0.2);
            color: #f87171;
            border: 1px solid rgba(239, 68, 68, 0.45);
        }
        .badge-partial {
            background-color: rgba(245, 158, 11, 0.2);
            color: #fbbf24;
            border: 1px solid rgba(245, 158, 11, 0.45);
        }
        .badge-ready {
            background-color: rgba(16, 185, 129, 0.2);
            color: #34d399;
            border: 1px solid rgba(16, 185, 129, 0.45);
        }
        div.stButton > button[kind="primary"] {
            background: linear-gradient(90deg, #6366f1 0%, #ec4899 100%);
            color: white;
            border: none;
            font-weight: 600;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def read_state() -> dict:
    if not STATE_FILE.exists():
        return {"concepts": {}}
    try:
        data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {"concepts": {}}
    except Exception:
        return {"concepts": {}}


def readiness_badge(status: str) -> str:
    normalized = (status or "").strip().lower()
    if normalized == "ready":
        return '<span class="badge badge-ready">READY</span>'
    if normalized == "blocked":
        return '<span class="badge badge-blocked">BLOCKED</span>'
    return '<span class="badge badge-partial">PARTIAL GAP</span>'


def compute_recommended_order(concepts: dict) -> list[str]:
    if not concepts:
        return []

    def depth_and_mastery(k: str, seen: set[str] | None = None) -> tuple[int, float]:
        if seen is None:
            seen = set()
        if k in seen:
            return (0, float(concepts.get(k, {}).get("mastery", 0.0)))
        seen = seen | {k}
        prereqs = [p for p in concepts.get(k, {}).get(
            "prereqs", []) if p in concepts]
        d = 0 if not prereqs else 1 + \
            max(depth_and_mastery(p, seen)[0] for p in prereqs)
        m = float(concepts.get(k, {}).get("mastery", 0.0))
        return (d, m)

    return sorted(concepts.keys(), key=lambda k: (depth_and_mastery(k)[0], depth_and_mastery(k)[1]))


def find_weakest_concept(concepts: dict) -> str:
    order = compute_recommended_order(concepts)
    if not order:
        return ""
    return min(concepts.keys(), key=lambda k: float(concepts[k].get("mastery", 0.0)))


def build_mind_map_dot(concepts: dict, target_key: str = "", next_key: str = "") -> str:
    dot_lines = [
        "digraph MindMap {",
        '  rankdir="LR";',
        '  bgcolor="transparent";',
        '  node [shape=box, style="rounded,filled", fontname="Sans-Serif", fontsize=11];',
        '  edge [color="#94a3b8", penwidth=1.8];',
    ]

    for name, info in concepts.items():
        score = float(info.get("mastery", 0.0))
        clamped = max(0.0, min(1.0, score))
        pct = int(round(clamped * 100))
        drill_tag = " [DRILL]" if clamped >= 0.7 else ""
        label = f"{name.replace('_', ' ').title()}\\n({pct}%{drill_tag})"

        if clamped < 0.4:
            fill, border, text_col = "#fee2e2", "#ef4444", "#7f1d1d"
        elif clamped < 0.7:
            fill, border, text_col = "#fef3c7", "#f59e0b", "#78350f"
        else:
            fill, border, text_col = "#dcfce7", "#10b981", "#064e3b"

        penwidth = "2.0"
        if name == next_key:
            border, penwidth = "#ec4899", "3.5"
        elif name == target_key:
            border, penwidth = "#4f46e5", "3.5"

        dot_lines.append(
            f'  "{name}" [label="{label}", fillcolor="{fill}", color="{border}", fontcolor="{text_col}", penwidth={penwidth}];'
        )
        for prereq in info.get("prereqs", []):
            if prereq in concepts:
                dot_lines.append(f'  "{prereq}" -> "{name}";')

    dot_lines.append("}")
    return "\n".join(dot_lines)


def build_steps_flowchart_dot(steps: list[str], title: str = "Study Flow") -> str:
    clean_steps = [s.strip().replace('"', "'")
                   for s in steps if s and s.strip()]
    if not clean_steps:
        clean_steps = ["Read explanation",
                       "Connect to exam topic", "Solve check question"]

    dot_lines = [
        "digraph FlowChart {",
        '  rankdir="LR";',
        '  bgcolor="transparent";',
        '  node [shape=box, style="rounded,filled", fillcolor="#e0e7ff", color="#4f46e5", fontcolor="#1e1b4b", fontname="Sans-Serif", fontsize=11];',
        '  edge [color="#6366f1", penwidth=2.0];',
    ]

    for idx, step_text in enumerate(clean_steps):
        node_id = f"step_{idx}"
        label = f"{idx + 1}. {step_text}"
        dot_lines.append(f'  {node_id} [label="{label}"];')
        if idx > 0:
            dot_lines.append(f'  step_{idx - 1} -> {node_id};')

    dot_lines.append("}")
    return "\n".join(dot_lines)


if "trace" not in st.session_state:
    st.session_state.trace = None
if "show_hint" not in st.session_state:
    st.session_state.show_hint = False
if "history" not in st.session_state:
    st.session_state.history = []
if "practice_set" not in st.session_state:
    st.session_state.practice_set = None
if "practice_topic_key" not in st.session_state:
    st.session_state.practice_topic_key = ""
if "practice_evals" not in st.session_state:
    st.session_state.practice_evals = {}

full_state = read_state()
concepts = full_state.get("concepts", {})

with st.sidebar:
    st.markdown("### 🎯 Exam Controls")
    exam_drill_mode = st.toggle(
        "Exam Drill Mode (Harder Multi-Step)",
        value=False,
        help="Automatically triggered when mastery >= 70%, or toggle ON anytime for tough multi-step exam questions.",
    )

    if concepts:
        avg_mastery = sum(
            max(0.0, min(1.0, float(v.get("mastery", 0.0)))) for v in concepts.values()
        ) / len(concepts)
        st.metric("Overall Exam Readiness",
                  f"{int(round(avg_mastery * 100))}%")

        st.markdown("### 📊 Mastery Tracker")
        for name, info in concepts.items():
            score = float(info.get("mastery", 0.0))
            clamped = max(0.0, min(1.0, score))
            pct = int(round(clamped * 100))
            label = name.replace("_", " ").title()
            drill_tag = " • Drill" if clamped >= 0.7 else ""
            st.markdown(f"**{label}** — `{pct}%`{drill_tag}")
            st.progress(clamped)

        st.divider()
        st.markdown("### 🎛️ Custom Mastery ('What If?')")
        selected_concept = st.selectbox(
            "Pick concept to adjust",
            options=list(concepts.keys()),
            format_func=lambda k: k.replace("_", " ").title(),
        )
        current_val = float(concepts[selected_concept].get("mastery", 0.0))
        new_val = st.slider(
            "Starting mastery score",
            min_value=0.0,
            max_value=1.0,
            value=round(max(0.0, min(1.0, current_val)), 2),
            step=0.05,
        )
        if st.button("Apply Mastery", use_container_width=True):
            set_concept_mastery(selected_concept, new_val)
            st.rerun()

        if st.button("Reset to Default Graph", use_container_width=True):
            reset_to_default_state()
            st.session_state.trace = None
            st.session_state.practice_set = None
            st.session_state.practice_evals = {}
            st.rerun()

    st.divider()
    st.markdown("### 💾 Syllabus Presets & Backup")
    presets = load_presets()
    preset_choice = st.selectbox(
        "Load saved syllabus", options=list(presets.keys()))
    if st.button("Load Preset", use_container_width=True):
        apply_preset(preset_choice)
        st.session_state.trace = None
        st.session_state.practice_set = None
        st.session_state.practice_evals = {}
        st.rerun()

    preset_save_name = st.text_input(
        "Save current graph as preset", placeholder="e.g., C Programming")
    if st.button("Save Preset", use_container_width=True):
        if preset_save_name.strip():
            save_preset(preset_save_name.strip(), full_state)
            st.success(f"Saved preset '{preset_save_name.strip()}'.")
            st.rerun()

    st.download_button(
        label="⬇️ Download study_state.json",
        data=json.dumps(full_state, indent=2),
        file_name="study_state.json",
        mime="application/json",
        use_container_width=True,
    )

st.markdown(
    """
    <div class="hero-banner">
        <h1>🧠 Exam Concept & Prerequisite Studio</h1>
        <p>Easy explanations • Prerequisite mind maps & flowcharts • Syllabus & file generator • Interactive exam drills</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if concepts:
    rec_order = compute_recommended_order(concepts)
    pretty_order = "  ➜  ".join(
        f"{k.replace('_', ' ').title()} ({int(round(float(concepts[k].get('mastery', 0.0)) * 100))}%)"
        for k in rec_order
    )
    st.info(
        f"**📌 Recommended Study Order (Foundations → Exam Topics):**  \n{pretty_order}")

with st.expander("📚 Syllabus-to-Mind-Map Generator (Paste Text or Attach Files)", expanded=not bool(concepts)):
    uploaded_files = st.file_uploader(
        "Attach syllabus or study note files from your laptop",
        type=["txt", "md", "csv", "json", "py", "pdf"],
        accept_multiple_files=True,
        help="Supports .txt, .md, .csv, .json, .py, and .pdf (with pypdf installed).",
    )
    syllabus_input = st.text_area(
        "Or paste your exam syllabus, topic, or study notes:",
        height=120,
        placeholder=(
            "Example:\n"
            "programming in c pointers and arrays\n"
            "or paste a full chapter syllabus here..."
        ),
    )
    g_col1, g_col2 = st.columns([2, 1])
    with g_col1:
        base_mastery = st.slider(
            "Default starting mastery for generated topics", 0.0, 1.0, 0.3, 0.05)
    with g_col2:
        st.write("")
        st.write("")
        gen_clicked = st.button("Generate Mind Map",
                                type="primary", use_container_width=True)

    if gen_clicked:
        uploaded_text = extract_text_from_uploads(uploaded_files)
        combined_input = "\n\n".join(
            part for part in [syllabus_input.strip(), uploaded_text] if part)
        if combined_input.strip():
            with st.spinner("Building prerequisite dependency graph..."):
                try:
                    generate_graph_from_syllabus(
                        combined_input, default_mastery=base_mastery)
                    st.session_state.trace = None
                    st.session_state.practice_set = None
                    st.session_state.practice_evals = {}
                    st.success(
                        "Generated concept graph and saved to study_state.json!")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not generate graph: {exc}")
        else:
            st.warning(
                "Paste syllabus/notes text or attach a file from your laptop first.")

tab_tutor, tab_visuals, tab_practice, tab_history = st.tabs(
    [
        "🎓 Guided Concept Tutor",
        "🗺️ Mind Map & Flowcharts",
        "📝 Exam Question Generator",
        "🕒 Study Session Log",
    ]
)

trace = st.session_state.trace
target_key = (trace.target_concept if trace else "").strip(
).lower().replace(" ", "_")
next_key = (trace.next_concept_to_review if trace else "").strip(
).lower().replace(" ", "_")

with tab_tutor:
    col_input, col_trace, col_weak = st.columns([4, 1.2, 1.4])
    with col_input:
        concept = st.text_input(
            "Which concept are you studying?",
            placeholder="e.g., pointers or eigenvalues",
            label_visibility="collapsed",
        )
    with col_trace:
        trace_clicked = st.button(
            "Trace It", type="primary", use_container_width=True)
    with col_weak:
        weak_clicked = st.button(
            "⚡ Pick Weakest Link", use_container_width=True)

    if trace_clicked:
        if concept.strip():
            st.session_state.show_hint = False
            with st.spinner("Tracing prerequisites and preparing an easy lesson..."):
                try:
                    st.session_state.trace = trace_concept(
                        concept.strip(), exam_drill_mode=exam_drill_mode)
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not trace concept: {exc}")
        else:
            st.warning("Type a concept name first.")

    if weak_clicked:
        weakest = find_weakest_concept(concepts)
        if weakest:
            st.session_state.show_hint = False
            with st.spinner(f"Focusing on your lowest-mastery topic: {weakest.replace('_', ' ')}..."):
                try:
                    st.session_state.trace = trace_concept(
                        f"Focus on my weakest concept '{weakest}' and show how it supports exam readiness.",
                        exam_drill_mode=exam_drill_mode,
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not trace weakest concept: {exc}")
        else:
            st.warning("No concepts available in study_state.json yet.")

    if trace is not None:
        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric("Target Concept",
                      trace.target_concept.replace("_", " ").title())
        with m2:
            st.metric("Next to Review",
                      trace.next_concept_to_review.replace("_", " ").title())
        with m3:
            st.markdown("**Readiness Status**")
            st.markdown(readiness_badge(trace.readiness),
                        unsafe_allow_html=True)

        missing_text = (
            ", ".join(p.replace("_", " ").title()
                      for p in trace.missing_prerequisites)
            if trace.missing_prerequisites
            else "None — looking solid!"
        )
        st.info(f"**Missing Prerequisites:** {missing_text}")

        st.markdown(
            f"""
            <div class="lesson-card">
                <h3>📘 Easy Explanation: {trace.next_concept_to_review.replace("_", " ").title()}</h3>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(trace.concept_explanation)

        st.markdown(
            """
            <div class="bridge-card">
                <h3>🔗 Exam Connection & Answer Feedback</h3>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(trace.bridge_explanation)

        st.markdown(
            """
            <div class="flow-card">
                <h3>🔀 Step-by-Step Flowchart</h3>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.graphviz_chart(
            build_steps_flowchart_dot(
                trace.flowchart_steps, title=trace.next_concept_to_review),
            use_container_width=True,
        )

        next_mastery = float(concepts.get(next_key, {}).get("mastery", 0.0))
        drill_active_now = exam_drill_mode or (next_mastery >= 0.7)
        q_header = "🔥 Exam Drill Question (Multi-Step)" if drill_active_now else "⚡ Quick Check Question"

        st.markdown(
            f"""
            <div class="question-card">
                <h3>{q_header}</h3>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(trace.check_question)

        h_col, _ = st.columns([1.4, 4.6])
        with h_col:
            if st.button("💡 Need a Hint? (No Spoilers)", use_container_width=True):
                st.session_state.show_hint = not st.session_state.show_hint

        if st.session_state.show_hint and trace.hint:
            st.warning(f"**Hint:** {trace.hint}")

        answer = st.text_area(
            "Your answer:", placeholder="Write your explanation or solution steps here...")
        if st.button("Submit Answer", type="primary"):
            if answer.strip():
                with st.spinner("Grading your answer and updating mastery..."):
                    try:
                        prompt = (
                            f"The student is working on '{trace.next_concept_to_review}' "
                            f"for target '{trace.target_concept}'. "
                            f"Check question was: '{trace.check_question}'. "
                            f"Student answered: '{answer.strip()}'. "
                            f"Evaluate the answer, call update_mastery for '{trace.next_concept_to_review}' "
                            f"with a score between 0.0 and 1.0, and give the next step."
                        )
                        updated_trace = trace_concept(
                            prompt, exam_drill_mode=exam_drill_mode)
                        updated_concepts = read_state().get("concepts", {})
                        new_score = float(updated_concepts.get(
                            next_key, {}).get("mastery", 0.0))

                        st.session_state.history.insert(
                            0,
                            {
                                "time": datetime.now().strftime("%H:%M:%S"),
                                "concept": trace.next_concept_to_review.replace("_", " ").title(),
                                "question": trace.check_question,
                                "answer": answer.strip(),
                                "feedback": updated_trace.bridge_explanation,
                                "mastery_after": f"{int(round(new_score * 100))}%",
                            },
                        )
                        st.session_state.trace = updated_trace
                        st.session_state.show_hint = False
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Could not grade answer: {exc}")
            else:
                st.warning("Write an answer before submitting.")

with tab_visuals:
    if concepts:
        st.subheader("🗺️ Prerequisite Mind Map")
        st.caption(
            "Green = >=70% mastery (Exam Drill threshold), Amber = 40–69%, Red = <40% • "
            "Pink border = Next to review • Indigo border = Target concept"
        )
        st.graphviz_chart(
            build_mind_map_dot(
                concepts, target_key=target_key, next_key=next_key),
            use_container_width=True,
        )

        st.divider()
        st.subheader("🔀 Active Topic Flowchart")
        if trace and trace.flowchart_steps:
            st.graphviz_chart(
                build_steps_flowchart_dot(
                    trace.flowchart_steps, title=trace.next_concept_to_review),
                use_container_width=True,
            )
        else:
            st.caption(
                "Trace a concept in the **Guided Concept Tutor** tab to generate a custom step flowchart for that topic."
            )
    else:
        st.info("Generate or load a syllabus first to view the mind map.")

with tab_practice:
    st.subheader("📝 Exam Practice Question Generator & Grader")
    topic_options = list(concepts.keys()) if concepts else ["pointers"]
    p_col1, p_col2, p_col3 = st.columns([2.5, 1.5, 1.5])
    with p_col1:
        chosen_topic = st.selectbox(
            "Select exam topic",
            options=topic_options,
            format_func=lambda k: k.replace("_", " ").title(),
        )
    with p_col2:
        diff_level = st.selectbox(
            "Difficulty",
            options=["Foundational", "Exam Multi-Step",
                     "Hard Trap / Edge Cases"],
            index=1,
        )
    with p_col3:
        q_count = st.number_input(
            "Number of questions", min_value=1, max_value=6, value=3, step=1)

    if st.button("Generate Practice Set", type="primary"):
        with st.spinner("Creating exam questions, hints, and solutions..."):
            try:
                st.session_state.practice_set = generate_practice_questions(
                    topic=chosen_topic.replace("_", " "),
                    num_questions=int(q_count),
                    difficulty=diff_level,
                )
                st.session_state.practice_topic_key = chosen_topic
                st.session_state.practice_evals = {}
            except Exception as exc:
                st.error(f"Could not generate questions: {exc}")

    practice_set = st.session_state.practice_set
    if practice_set is not None:
        st.markdown(
            f"### Practice Set: {practice_set.topic.title()} ({practice_set.difficulty})")
        active_topic_key = st.session_state.practice_topic_key or chosen_topic

        for idx, item in enumerate(practice_set.questions, start=1):
            with st.container(border=True):
                st.markdown(
                    f"**Q{idx} [{item.question_type}]:** {item.question}")

                user_ans = st.text_area(
                    f"Your answer for Q{idx}:",
                    key=f"pq_ans_{idx}",
                    height=95,
                    placeholder="Write your answer or step-by-step work here...",
                )

                b_col1, b_col2 = st.columns([1.6, 4.4])
                with b_col1:
                    eval_clicked = st.button(
                        f"Evaluate Q{idx}",
                        key=f"pq_eval_btn_{idx}",
                        type="primary",
                        use_container_width=True,
                    )

                if eval_clicked:
                    if user_ans.strip():
                        with st.spinner(f"Grading Q{idx}..."):
                            try:
                                result = evaluate_practice_answer(
                                    topic_key=active_topic_key,
                                    question=item.question,
                                    reference_solution=item.solution_and_explanation,
                                    student_answer=user_ans.strip(),
                                )
                                st.session_state.practice_evals[idx] = result
                                st.session_state.history.insert(
                                    0,
                                    {
                                        "time": datetime.now().strftime("%H:%M:%S"),
                                        "concept": f"{practice_set.topic.title()} (Practice Q{idx})",
                                        "question": item.question,
                                        "answer": user_ans.strip(),
                                        "feedback": (
                                            f"[{result.verdict} • {result.score_out_of_10}/10] "
                                            f"{result.what_you_got_right} | Fix: {result.what_to_fix}"
                                        ),
                                        "mastery_after": f"{int(round(result.updated_mastery * 100))}%",
                                    },
                                )
                                st.rerun()
                            except Exception as exc:
                                st.error(f"Could not evaluate Q{idx}: {exc}")
                    else:
                        st.warning(
                            f"Type your answer for Q{idx} before evaluating.")

                eval_res = st.session_state.practice_evals.get(idx)
                if eval_res is not None:
                    score_line = (
                        f"**Verdict:** {eval_res.verdict} • **Score:** `{eval_res.score_out_of_10}/10` • "
                        f"**Updated Mastery:** `{int(round(eval_res.updated_mastery * 100))}%`"
                    )
                    if eval_res.verdict == "Correct":
                        st.success(score_line)
                    elif eval_res.verdict == "Partially Correct":
                        st.warning(score_line)
                    else:
                        st.error(score_line)

                    st.markdown(
                        f"**✅ What you got right:** {eval_res.what_you_got_right}")
                    st.markdown(
                        f"**🛠️ What to fix / watch out for:** {eval_res.what_to_fix}")
                    st.markdown(
                        f"**🎯 Model answer:** {eval_res.ideal_short_answer}")

                with st.expander("💡 View Hint"):
                    st.write(item.hint)
                with st.expander("✅ View Full Step-by-Step Solution"):
                    st.markdown(item.solution_and_explanation)

with tab_history:
    st.subheader("🕒 Study Session Log")
    if not st.session_state.history:
        st.caption(
            "No answers graded yet this session. Submit an answer in **Guided Concept Tutor** or **Exam Question Generator** to log your progress."
        )
    else:
        if st.button("Clear Session Log"):
            st.session_state.history = []
            st.rerun()
        for entry in st.session_state.history:
            with st.container(border=True):
                st.markdown(
                    f"**{entry['concept']}** — Mastery after answer: `{entry['mastery_after']}` • *{entry['time']}*"
                )
                st.markdown(f"**Question:** {entry['question']}")
                st.markdown(f"**Your Answer:** {entry['answer']}")
                st.markdown(f"**Feedback:** {entry['feedback']}")
