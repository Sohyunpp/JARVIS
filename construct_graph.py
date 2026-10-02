"""Build outlet-specific HippoRAG indexes for JARVIS.

This script indexes the full article text corpus for one outlet at a time.
Run it separately for CNN and Fox News.

Examples
--------
python construct_graph.py --input data/CNN_latest.xlsx --style cnn
python construct_graph.py --input data/FoxNews_latest.xlsx --style fox
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd
from hipporag import HippoRAG


DEFAULT_LLM_MODEL = "gpt-4.1-nano"
DEFAULT_EMBEDDING_MODEL = "text-embedding-ada-002"
DEFAULT_CONTENT_COLUMN = "Content"


def load_documents(input_path: Path, content_column: str) -> list[str]:
    """Load non-empty article texts from a CSV or Excel file."""
    suffix = input_path.suffix.lower()

    if suffix == ".csv":
        frame = pd.read_csv(input_path)
    elif suffix in {".xlsx", ".xls"}:
        frame = pd.read_excel(input_path)
    else:
        raise ValueError(
            f"Unsupported input format: {input_path.suffix}. "
            "Use .csv, .xlsx, or .xls."
        )

    if content_column not in frame.columns:
        available = ", ".join(map(str, frame.columns))
        raise KeyError(
            f"Column '{content_column}' was not found in {input_path}. "
            f"Available columns: {available}"
        )

    documents = [
        str(text).strip()
        for text in frame[content_column].dropna().tolist()
        if str(text).strip()
    ]

    if not documents:
        raise ValueError(
            f"No non-empty documents were found in column '{content_column}'."
        )

    return documents


def build_index(
    input_path: Path,
    style: str,
    output_dir: Path,
    content_column: str,
    llm_model: str,
    embedding_model: str,
) -> None:
    """Build and persist a HippoRAG index for one outlet corpus."""
    if not os.getenv("OPENAI_API_KEY"):
        raise EnvironmentError(
            "OPENAI_API_KEY is not set. Export the key in your shell or "
            "load it from a local .env file before running this script."
        )

    documents = load_documents(input_path, content_column)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[JARVIS] Outlet style: {style}")
    print(f"[JARVIS] Input file: {input_path}")
    print(f"[JARVIS] Documents: {len(documents)}")
    print(f"[JARVIS] Index directory: {output_dir}")

    hipporag = HippoRAG(
        save_dir=str(output_dir),
        llm_model_name=llm_model,
        embedding_model_name=embedding_model,
    )

    try:
        hipporag.index(docs=documents)
    finally:
        close = getattr(hipporag, "close", None)
        if callable(close):
            close()

    print("[JARVIS] HippoRAG index construction completed.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build an outlet-specific HippoRAG index for JARVIS."
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to the CNN or Fox News corpus (.csv/.xlsx/.xls).",
    )
    parser.add_argument(
        "--style",
        choices=["cnn", "fox"],
        required=True,
        help="Outlet style represented by the corpus.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Directory in which HippoRAG stores the index. "
            "Default: outputs/<style>_profiles"
        ),
    )
    parser.add_argument(
        "--content-column",
        default=DEFAULT_CONTENT_COLUMN,
        help=f"Column containing full article text. Default: {DEFAULT_CONTENT_COLUMN}",
    )
    parser.add_argument(
        "--llm-model",
        default=DEFAULT_LLM_MODEL,
        help=f"HippoRAG extraction LLM. Default: {DEFAULT_LLM_MODEL}",
    )
    parser.add_argument(
        "--embedding-model",
        default=DEFAULT_EMBEDDING_MODEL,
        help=f"HippoRAG embedding model. Default: {DEFAULT_EMBEDDING_MODEL}",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Input file not found: {args.input}")

    output_dir = args.output_dir or Path("outputs") / f"{args.style}_profiles"

    build_index(
        input_path=args.input,
        style=args.style,
        output_dir=output_dir,
        content_column=args.content_column,
        llm_model=args.llm_model,
        embedding_model=args.embedding_model,
    )


if __name__ == "__main__":
    main()