from pathlib import Path

import pytest

from eng_spec_rag import EngineeringSpecAssistant

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "data" / "sample_docs"


@pytest.fixture(scope="module")
def assistant() -> EngineeringSpecAssistant:
    rag = EngineeringSpecAssistant()
    assert rag.ingest_path(DOCS) >= 8
    return rag


@pytest.mark.parametrize(
    ("question", "expected_source", "expected_section", "expected_text"),
    [
        (
            "What is the peak output current and for how long?",
            "motor-controller-datasheet.md",
            "Electrical Ratings",
            "20 A",
        ),
        (
            "At what heatsink temperature does the controller shut down?",
            "motor-controller-datasheet.md",
            "Thermal Limits",
            "105 degrees",
        ),
        (
            "What pressure range does the sensor measure?",
            "pressure-sensor-manual.md",
            "Measurement Range",
            "16 bar",
        ),
        (
            "How tightly should the pressure sensor be installed?",
            "pressure-sensor-manual.md",
            "Installation",
            "18 newton metres",
        ),
    ],
)
def test_retrieval_finds_the_right_section(
    assistant, question, expected_source, expected_section, expected_text
):
    hits = assistant.retrieve(question, k=3)
    assert hits
    assert hits[0].chunk.source == expected_source
    assert hits[0].chunk.section == expected_section
    assert expected_text in hits[0].chunk.text


def test_metadata_filter_restricts_source(assistant):
    hits = assistant.retrieve(
        "supply voltage",
        source="pressure-sensor-manual.md",
    )
    assert hits
    assert {hit.chunk.source for hit in hits} == {"pressure-sensor-manual.md"}


def test_section_filter_restricts_section(assistant):
    hits = assistant.retrieve("temperature", section="Thermal Limits")
    assert hits
    assert {hit.chunk.section for hit in hits} == {"Thermal Limits"}


def test_answer_contains_exact_citation(assistant):
    answer = assistant.ask("What is the continuous output current?")
    assert "12 A" in answer.text
    assert "[motor-controller-datasheet.md — Electrical Ratings]" in answer.text
    assert answer.citations


def test_unknown_question_is_not_invented(assistant):
    answer = assistant.ask("What is the warranty period in years?")
    # Extractive mode may return the closest passage, but it must always cite it.
    assert answer.citations or "could not find" in answer.text
