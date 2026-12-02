# Exam Concept & Prerequisite Studio

An interactive study and exam-preparation app powered by Gemini (`google-genai`), Streamlit, Pydantic, and Graphviz.

## Features
- **Guided Concept Tutor:** Traces prerequisites, spots weak foundations, explains concepts step by step, and asks check questions (with hints and answer grading).
- **Prerequisite Mind Map & Flowcharts:** Visualizes concept dependencies, mastery color-coding, and study flowcharts via Graphviz.
- **Syllabus-to-Mind-Map Generator:** Builds a concept graph from pasted notes, syllabus text, or uploaded files (`.txt`, `.md`, `.csv`, `.json`, `.py`, `.pdf`).
- **Exam Drill Mode & Question Generator:** Generates practice questions with hints, step-by-step solutions, and AI answer grading.
- **Mastery Controls & Session Log:** Adjust "what-if" mastery scores, save/load syllabus presets, and review your session history.

## Setup & Run Locally
1. Install dependencies from `requirements.txt`:
   ```bash
   pip install -r requirements.txt
