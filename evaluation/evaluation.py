"""Compare saved LDA, NMF, and optional BERTopic keywords on the same dataset."""

import argparse
from pathlib import Path

import pandas as pd
from gensim.corpora import Dictionary
from gensim.models import CoherenceModel

from lda_model import find_text_column, tokenize_documents


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = PROJECT_DIR / "data" / "cleaned_news.csv"
DEFAULT_LDA_TOPICS = PROJECT_DIR / "lda_topics.csv"
DEFAULT_NMF_TOPICS = PROJECT_DIR / "nmf_topics.csv"
DEFAULT_RESULTS = PROJECT_DIR / "comparison_results.csv"
DEFAULT_TABLE = PROJECT_DIR / "model_comparison.md"
DEFAULT_REPORT = PROJECT_DIR / "results_section.md"
KEYWORD_COLUMN_CANDIDATES = ("keywords", "topic_words", "words")


def read_topic_words(path: Path, model_name: str) -> list[list[str]]:
    """Read comma-separated topic keywords from a model's exported CSV."""
    if not path.is_file():
        raise FileNotFoundError(f"{model_name} topic file not found: {path}")

    topics_data = pd.read_csv(path)
    keyword_column = next(
        (
            column
            for column in KEYWORD_COLUMN_CANDIDATES
            if column in topics_data.columns
        ),
        None,
    )
    if keyword_column is None:
        raise ValueError(
            f"{path} must contain a 'keywords', 'topic_words', or 'words' column."
        )

    topics = []
    for _, row in topics_data.iterrows():
        raw_keywords = row[keyword_column]
        if pd.isna(raw_keywords):
            continue
        words = [
            word.strip().lower()
            for word in str(raw_keywords).split(",")
            if word.strip()
        ]
        if str(row.get("topic_id", "")) == "-1":
            continue
        if words:
            topics.append(words)
    if not topics:
        raise ValueError(f"No usable topic keywords found in {path}.")
    return topics


def score_topics(
    topics: list[list[str]],
    tokenized_documents: list[list[str]],
    dictionary: Dictionary,
) -> tuple[float, float, int]:
    """Return mean c_v coherence and topic diversity for one model."""
    known_topics = [
        [word for word in topic if word in dictionary.token2id]
        for topic in topics
    ]
    known_topics = [topic for topic in known_topics if topic]
    if not known_topics:
        raise ValueError(
            "None of the exported topic keywords appear in the cleaned dataset."
        )


    coherence_scores = CoherenceModel(
        topics=known_topics,
        texts=tokenized_documents,
        dictionary=dictionary,
        coherence="c_v",
    ).get_coherence_per_topic()
    all_words = [word for topic in known_topics for word in topic]
    topic_diversity = len(set(all_words)) / len(all_words)
    return (
        sum(coherence_scores) / len(coherence_scores),
        topic_diversity,
        len(known_topics),
    )


def markdown_table(results: pd.DataFrame) -> str:
    """Format evaluation rows as a Markdown table."""
    lines = [
        "| Model | Topics evaluated | Mean c_v coherence | Topic diversity |",
        "|---|---:|---:|---:|",
    ]
    for _, row in results.iterrows():
        lines.append(
            f"| {row['model']} | {row['topics_evaluated']} | "
            f"{row['coherence_c_v']:.4f} | {row['topic_diversity']:.4f} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calculate comparable topic coherence and diversity metrics."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_DATASET,
        help=f"Cleaned dataset CSV (default: {DEFAULT_DATASET})",
    )
    parser.add_argument(
        "--text-column",
        help="Column containing article text; detected automatically when omitted.",
    )
    parser.add_argument(
        "--lda-topics",
        type=Path,
        default=DEFAULT_LDA_TOPICS,
        help=f"LDA topic CSV (default: {DEFAULT_LDA_TOPICS})",
    )
    parser.add_argument(
        "--nmf-topics",
        type=Path,
        default=DEFAULT_NMF_TOPICS,
        help=f"NMF topic CSV (default: {DEFAULT_NMF_TOPICS})",
    )
    parser.add_argument(
        "--bertopic-topics",
        type=Path,
        help="Optional BERTopic CSV with a topic_id and keywords column.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_RESULTS,
        help=f"Comparison CSV (default: {DEFAULT_RESULTS})",
    )
    parser.add_argument(
        "--table",
        type=Path,
        default=DEFAULT_TABLE,
        help=f"Markdown comparison table (default: {DEFAULT_TABLE})",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=DEFAULT_REPORT,
        help=f"Markdown report results section (default: {DEFAULT_REPORT})",
    )
    args = parser.parse_args()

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

        dictionary = Dictionary(tokenized_documents)
        model_files = [
            ("LDA", args.lda_topics),
            ("NMF", args.nmf_topics),
        ]
        if args.bertopic_topics:
            model_files.append(("BERTopic", args.bertopic_topics))

        rows = []
        topic_details = {}
        for model_name, topics_path in model_files:
            topics = read_topic_words(topics_path, model_name)
            topic_details[model_name] = topics
            coherence, diversity, topics_evaluated = score_topics(
                topics,
                tokenized_documents,
                dictionary,
            )
            rows.append(
                {
                    "model": model_name,
                    "topics_evaluated": topics_evaluated,
                    "coherence_c_v": coherence,
                    "topic_diversity": diversity,
                }
            )
    except (OSError, ValueError, pd.errors.ParserError) as error:
        parser.error(str(error))

    results = pd.DataFrame(rows)
    table = markdown_table(results)
    missing_bertopic_note = ""
    if args.bertopic_topics is None:
        missing_bertopic_note = (
            "\n\nBERTopic results were not provided, so this comparison includes "
            "LDA and NMF only. To include BERTopic, pass its exported topic-keyword "
            "CSV with `--bertopic-topics`."
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.table.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, index=False)
    args.table.write_text(
        "# Model Comparison\n\n"
        "All models are evaluated on the same cleaned news dataset. "
        "Higher c_v coherence and topic diversity are generally preferable; "
        "these metrics should also be checked against human interpretation.\n\n"
        f"{table}{missing_bertopic_note}\n",
        encoding="utf-8",
    )

    best_coherence = results.loc[results["coherence_c_v"].idxmax()]
    best_diversity = results.loc[results["topic_diversity"].idxmax()]
    topic_sections = []
    for model_name, topics in topic_details.items():
        topic_lines = "\n".join(
            f"- **Topic {topic_id}:** {', '.join(words)}"
            for topic_id, words in enumerate(topics, start=1)
        )
        topic_sections.append(f"## {model_name} results\n\n{topic_lines}")
    model_sections = "\n\n".join(topic_sections)
    if args.bertopic_topics is None:
        bertopic_comparison = (
            "BERTopic output was not supplied, so its score and keywords are not "
            "included. Re-run with `--bertopic-topics <path>` to compare it using "
            "the same dataset and metrics."
        )
    else:
        bertopic_comparison = (
            "BERTopic output was evaluated alongside LDA and NMF using the same "
            "dataset and metrics shown in the table."
        )
    report = (
        "# Results\n\n"
        "## Model implementation\n\n"
        "The LDA baseline uses Gensim with bag-of-words documents. The NMF "
        "baseline uses scikit-learn NMF over a TF-IDF document-term matrix. "
        "Both export the top ten keywords for each topic.\n\n"
        f"{model_sections}\n\n"
        "## BERTopic comparison\n\n"
        f"{bertopic_comparison}\n\n"
        "## Evaluation metrics\n\n"
        f"The models were evaluated on the same cleaned dataset "
        f"({len(tokenized_documents)} usable articles; text column: "
        f"`{text_column}`). Mean c_v coherence estimates the interpretability "
        "of topic-word groupings, while topic diversity is the proportion of "
        "unique keywords across the evaluated topics. Higher values can be "
        "useful signals, but neither metric replaces human interpretation.\n\n"
        f"{table}\n\n"
        "## Final observations\n\n"
        f"The highest mean c_v coherence was observed for **{best_coherence['model']}** "
        f"({best_coherence['coherence_c_v']:.4f}); the highest topic diversity "
        f"was observed for **{best_diversity['model']}** "
        f"({best_diversity['topic_diversity']:.4f}). Review the listed keywords "
        "for topic relevance and overlap before drawing a final conclusion.\n"
    )
    args.report.write_text(report, encoding="utf-8")
    print(f"Articles evaluated: {len(tokenized_documents)}")
    print(f"Text column: {text_column}")
    print(table)
    print(f"Comparison CSV saved to: {args.output}")
    print(f"Comparison table saved to: {args.table}")
    print(f"Report section saved to: {args.report}")


if __name__ == "__main__":
    main()
