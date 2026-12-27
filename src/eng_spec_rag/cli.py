from __future__ import annotations

import argparse
from pathlib import Path

from .assistant import EngineeringSpecAssistant

DEFAULT_DOCS = Path(__file__).resolve().parents[2] / "data" / "sample_docs"


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask engineering documents a question.")
    parser.add_argument("question")
    parser.add_argument("--docs", default=str(DEFAULT_DOCS), help="File or folder to index")
    parser.add_argument("--source", help="Only search this source filename")
    parser.add_argument("--section", help="Only search this exact section")
    parser.add_argument("-k", type=int, default=4, help="Chunks to retrieve")
    args = parser.parse_args()

    assistant = EngineeringSpecAssistant()
    count = assistant.ingest_path(args.docs)
    answer = assistant.ask(
        args.question, k=args.k, source=args.source, section=args.section
    )
    print(f"Indexed {count} chunks.\n")
    print(answer.text)


if __name__ == "__main__":
    main()
