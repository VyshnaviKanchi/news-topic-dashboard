"""Train an NMF topic model on a cleaned news dataset stored as a CSV file."""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = PROJECT_DIR / "data" / "cleaned_news.csv"
DEFAULT_OUTPUT = PROJECT_DIR / "nmf_topics.csv"
TEXT_COLUMN_CANDIDATES = (
    "text",
    "article_text",
    "content",
    "article",
    "news",
    "description",
    "body",
    "headline",
    "title",
)


def find_text_column(data: pd.DataFrame, requested_column: str | None) -> str:
    """Choose the requested text column or detect a common text-column name."""
    if requested_column:
        if requested_column not in data.columns:
            raise ValueError(
                f"Text column {requested_column!r} was not found. "
                f"Available columns: {', '.join(map(str, data.columns))}"
            )
        return requested_column

    columns_by_lowercase = {str(column).lower(): column for column in data.columns}
    for candidate in TEXT_COLUMN_CANDIDATES:
        if candidate in columns_by_lowercase:
            return columns_by_lowercase[candidate]

    text_columns = [
        column
        for column in data.columns
        if pd.api.types.is_string_dtype(data[column].dtype)
    ]
    if len(text_columns) == 1:
        return text_columns[0]
    if not text_columns:
        raise ValueError("No text columns found in the CSV file.")
    raise ValueError(
        "Could not determine which column contains article text. "
        f"Choose one with --text-column. Available columns: "
        f"{', '.join(map(str, data.columns))}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train an NMF model and save its top keywords for each topic."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"CSV dataset path (default: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "--text-column",
        help="Column containing article text; detected automatically when omitted.",
    )
    parser.add_argument(
        "--topics",
        type=int,
        default=5,
        help="Number of topics to generate (default: 5).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"CSV path for topic keywords (default: {DEFAULT_OUTPUT})",
    )
    args = parser.parse_args()

    if args.topics < 1:
        parser.error("--topics must be at least 1.")
    if not args.input.is_file():
        parser.error(
            f"Dataset not found: {args.input}. Put your cleaned CSV there or use --input."
        )

    try:
        data = pd.read_csv(args.input)
        text_column = find_text_column(data, args.text_column)
        documents = data[text_column].dropna().astype(str)
        documents = documents[documents.str.strip().ne("")]
        if documents.empty:
            raise ValueError(f"No usable article text found in column {text_column!r}.")

        vectorizer = TfidfVectorizer(
            stop_words="english",
            max_features=50000,
        )
        document_term_matrix = vectorizer.fit_transform(documents)
        feature_names = vectorizer.get_feature_names_out()
        if args.topics > min(document_term_matrix.shape):
            raise ValueError(
                f"--topics ({args.topics}) cannot exceed the smaller of the "
                f"document count ({document_term_matrix.shape[0]}) and vocabulary "
                f"size ({document_term_matrix.shape[1]})."
            )

        model = NMF(
            n_components=args.topics,
            init="nndsvda",
            random_state=42,
            max_iter=400,
        )
        model.fit_transform(document_term_matrix)
    except (OSError, ValueError, pd.errors.ParserError) as error:
        parser.error(str(error))

    rows = []
    for topic_id, weights in enumerate(model.components_, start=1):
        top_indices = weights.argsort()[-10:][::-1]
        keywords = ", ".join(feature_names[index] for index in top_indices)
        rows.append(
            {
                "model": "NMF",
                "topic_id": topic_id,
                "keywords": keywords,
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)
    print(f"Articles used: {document_term_matrix.shape[0]}")
    print(f"Text column: {text_column}")
    print(f"Topic results saved to: {args.output}")
    for row in rows:
        print(f"Topic {row['topic_id']}: {row['keywords']}")


if __name__ == "__main__":
    main()
