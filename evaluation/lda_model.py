"""Train an LDA topic model on a cleaned news dataset stored as a CSV file."""

import argparse
from pathlib import Path

import pandas as pd
from gensim.corpora import Dictionary
from gensim.models import CoherenceModel, LdaModel
from gensim.parsing.preprocessing import STOPWORDS
from gensim.utils import simple_preprocess


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = PROJECT_DIR / "data" / "cleaned_news.csv"
DEFAULT_OUTPUT = PROJECT_DIR / "lda_topics.csv"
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


def tokenize_documents(documents: pd.Series) -> list[list[str]]:
    """Normalize article text into tokens and remove common English stop words."""
    tokenized_documents = []
    for document in documents.dropna():
        tokens = [
            token
            for token in simple_preprocess(str(document), deacc=True)
            if token not in STOPWORDS
        ]
        if tokens:
            tokenized_documents.append(tokens)
    return tokenized_documents


def train_lda(
    tokenized_documents: list[list[str]],
    number_of_topics: int,
    passes: int,
) -> tuple[LdaModel, Dictionary, list[list[tuple[int, int]]]]:
    """Fit an LDA model and return its model, dictionary, and document corpus."""
    dictionary = Dictionary(tokenized_documents)
    if len(dictionary) == 0:
        raise ValueError("No usable words remain after text preprocessing.")

    corpus = [dictionary.doc2bow(document) for document in tokenized_documents]
    model = LdaModel(
        corpus=corpus,
        id2word=dictionary,
        num_topics=number_of_topics,
        random_state=42,
        passes=passes,
        alpha="auto",
    )
    return model, dictionary, corpus


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train an LDA model and calculate its c_v topic coherence."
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
        "--passes",
        type=int,
        default=10,
        help="Number of training passes (default: 10).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"CSV path for topic keywords and coherence (default: {DEFAULT_OUTPUT})",
    )
    args = parser.parse_args()

    if args.topics < 1:
        parser.error("--topics must be at least 1.")
    if args.passes < 1:
        parser.error("--passes must be at least 1.")
    if not args.input.is_file():
        parser.error(
            f"Dataset not found: {args.input}. Put your cleaned CSV there or use --input."
        )

    try:
        data = pd.read_csv(args.input)
        text_column = find_text_column(data, args.text_column)
        tokenized_documents = tokenize_documents(data[text_column])
        if not tokenized_documents:
            raise ValueError(f"No usable article text found in column {text_column!r}.")

        model, dictionary, corpus = train_lda(
            tokenized_documents,
            number_of_topics=args.topics,
            passes=args.passes,
        )
        topic_terms = model.show_topics(
            num_topics=args.topics,
            num_words=10,
            formatted=False,
        )
        coherence = CoherenceModel(
            topics=[[word for word, _ in terms] for _, terms in topic_terms],
            texts=tokenized_documents,
            dictionary=dictionary,
            coherence="c_v",
        ).get_coherence()
    except (OSError, ValueError, pd.errors.ParserError) as error:
        parser.error(str(error))

    rows = []
    for topic_id, terms in topic_terms:
        keywords = ", ".join(word for word, _ in terms)
        rows.append(
            {
                "model": "LDA",
                "topic_id": topic_id + 1,
                "keywords": keywords,
                "coherence_c_v": coherence,
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)
    print(f"Articles used: {len(corpus)}")
    print(f"Text column: {text_column}")
    print(f"LDA c_v coherence: {coherence:.4f}")
    print(f"Topic results saved to: {args.output}")
    for row in rows:
        print(f"Topic {row['topic_id']}: {row['keywords']}")


if __name__ == "__main__":
    main()
