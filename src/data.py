import os
import pandas as pd

RAW = "data/raw/News_Category_Dataset_v3.json"
OUT = "artifacts/clean_data.parquet"

def build(n=25000, seed=42):
    os.makedirs("artifacts", exist_ok=True)
    df = pd.read_json(RAW, lines=True)
    print("Raw rows:", len(df))

    df["headline"] = df["headline"].fillna("").str.strip()
    df["short_description"] = df["short_description"].fillna("").str.strip()
    df = df[df["headline"].str.len() > 10]
    df = df.drop_duplicates(subset="headline")
    df["date"] = pd.to_datetime(df["date"])
    df["text"] = (df["headline"] + ". " + df["short_description"]).str.strip(". ")

    df = df.sample(n=min(n, len(df)), random_state=seed).reset_index(drop=True)
    df[["date", "category", "headline", "text"]].to_parquet(OUT, index=False)
    df[["date", "category", "headline", "text"]].to_csv("data/cleaned_news.csv", index=False)

    print("Clean rows:", len(df))
    print("Date range:", df["date"].min().date(), "to", df["date"].max().date())
    print(df["date"].dt.year.value_counts().sort_index())

if __name__ == "__main__":
    build()