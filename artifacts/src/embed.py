import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

df = pd.read_parquet("artifacts/clean_data.parquet")
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

emb = model.encode(df["text"].tolist(), batch_size=64, show_progress_bar=True)
np.save("artifacts/embeddings.npy", emb)
print("Saved embeddings:", emb.shape)