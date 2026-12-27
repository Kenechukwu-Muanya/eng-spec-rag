"""Gradio UI. Run: pip install -e '.[ui]' && python app.py"""

from pathlib import Path

import gradio as gr

from eng_spec_rag import EngineeringSpecAssistant

ROOT = Path(__file__).resolve().parent
assistant = EngineeringSpecAssistant()
assistant.ingest_path(ROOT / "data" / "sample_docs")


def answer(question: str, source: str, section: str) -> str:
    result = assistant.ask(
        question,
        source=source.strip() or None,
        section=section.strip() or None,
    )
    return result.text


demo = gr.Interface(
    fn=answer,
    inputs=[
        gr.Textbox(label="Question", placeholder="What is the peak current?"),
        gr.Textbox(label="Source filter (optional)", placeholder="motor-controller-datasheet.md"),
        gr.Textbox(label="Section filter (optional)", placeholder="Electrical Ratings"),
    ],
    outputs=gr.Textbox(label="Grounded answer with citations", lines=8),
    title="Engineering Spec & Datasheet RAG Assistant",
    description="Answers are extracted from indexed documents and cited by source and section.",
)

if __name__ == "__main__":
    demo.launch()
