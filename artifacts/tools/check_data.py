import pandas as pd

SCHEMA = {
    "topic_info.parquet": {"Topic", "Count", "Name"},
    "topics_over_time.parquet": {"Topic", "Frequency", "Timestamp"},
    "docs_topics.parquet": {"date", "headline", "topic", "x", "y"},
}

def main(folder="artifacts/"):
    ok = True
    data = {}
    for name, cols in SCHEMA.items():
        try:
            df = pd.read_parquet(folder + name)
        except FileNotFoundError:
            print(f"FAIL  {name}: file not found")
            ok = False
            continue
        missing = cols - set(df.columns)
        if missing:
            print(f"FAIL  {name}: missing columns {sorted(missing)}")
            ok = False
        else:
            print(f"PASS  {name}: {len(df)} rows")
            data[name] = df

    if len(data) == 3:
        known = set(data["topic_info.parquet"]["Topic"])
        used = set(data["docs_topics.parquet"]["topic"])
        unknown = used - known
        if unknown:
            print(f"WARN  docs_topics has topic IDs missing from topic_info: {sorted(unknown)[:10]}")
        try:
            pd.to_datetime(data["topics_over_time.parquet"]["Timestamp"])
            pd.to_datetime(data["docs_topics.parquet"]["date"])
        except Exception:
            print("FAIL  date columns cannot be read as dates")
            ok = False

    print("\nALL GOOD" if ok else "\nFix the FAIL lines above, then run again")

if __name__ == "__main__":
    main()