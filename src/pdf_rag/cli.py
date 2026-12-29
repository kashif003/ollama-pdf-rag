"""Command-line interface: `pdf-rag index` and `pdf-rag ask`."""

import argparse
from pathlib import Path

from pdf_rag import config
from pdf_rag.generation import stream_answer
from pdf_rag.indexing import build_index, load_index
from pdf_rag.retrieval import retrieve


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="pdf-rag", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    index_parser = commands.add_parser("index", help="build the index from a PDF")
    index_parser.add_argument("pdf", nargs="?", type=Path, default=config.DEFAULT_PDF)

    ask_parser = commands.add_parser("ask", help="ask a question about the PDF")
    ask_parser.add_argument("question")

    args = parser.parse_args(argv)

    if args.command == "index":
        count = build_index(args.pdf)
        print(f"Indexed {count} chunks from {args.pdf}")
    else:
        index, chunks = load_index()
        sources = retrieve(args.question, index, chunks)
        for piece in stream_answer(args.question, sources):
            print(piece, end="", flush=True)
        print("\nSources: pages", ", ".join(str(c["page_number"]) for c in sources))


if __name__ == "__main__":
    main()
