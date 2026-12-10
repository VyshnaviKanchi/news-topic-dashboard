import numpy as np
import pandas as pd
from bertopic import BERTopic
from umap import UMAP
from hdbscan import HDBSCAN
from sklearn.feature_extraction.text import CountVectorizer
from sentence_transformers import SentenceTransformer

df = pd.read_parquet("artifacts/clean_data.parquet")
emb = np.load("artifacts/embeddings.npy")
docs = df["text"].tolist()

umap_model = UMAP(n_neighbors=15, n_components=5, min_dist=0.0,
                  metric="cosine", random_state=42)
hdb_model = HDBSCAN(min_cluster_size=40, min_samples=10,
                    cluster_selection_method="eom", prediction_data=True)
vectorizer = CountVectorizer(stop_words="english", min_df=5)

topic_model = BERTopic(
    embedding_model=SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2"),
    umap_model=umap_model,
    hdbscan_model=hdb_model,
    vectorizer_model=vectorizer,
    top_n_words=10,
    verbose=True,
)

topics, _ = topic_model.fit_transform(docs, emb)
df["topic"] = topics

# 2D coordinates for the dashboard map
coords = UMAP(n_neighbors=15, n_components=2, min_dist=0.0,
              metric="cosine", random_state=42).fit_transform(emb)
df["x"], df["y"] = coords[:, 0], coords[:, 1]

# topic trends over time
tot = topic_model.topics_over_time(docs, df["date"].tolist(), nr_bins=40)
tot.to_parquet("artifacts/topics_over_time.parquet", index=False)

info = topic_model.get_topic_info()[["Topic", "Count", "Name"]]
info.to_parquet("artifacts/topic_info.parquet", index=False)
# keywords per topic, for evaluation/evaluation.py
rows = []
for t in topic_model.get_topics():
    if t == -1:
        continue
    words = [w for w, _ in topic_model.get_topic(t)]
    rows.append({"model": "BERTopic", "topic_id": t, "keywords": ", ".join(words)})
pd.DataFrame(rows).to_csv("evaluation/bertopic_topics.csv", index=False)
print("Number of BERTopic topics (use this as K):", len(rows))
df.drop(columns=["text"]).to_parquet("artifacts/docs_topics.parquet", index=False)

topic_model.save("artifacts/bertopic_model", serialization="safetensors",
                 save_ctfidf=True,
                 save_embedding_model="sentence-transformers/all-MiniLM-L6-v2")

print(info.head(15))
print("Topics found:", (info["Topic"] != -1).sum())
print("Outlier share:", round((df["topic"] == -1).mean(), 3))