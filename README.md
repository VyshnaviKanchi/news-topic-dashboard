# News Topic Discovery Dashboard

Unsupervised topic modelling on HuffPost news headlines using BERTopic,
shown in an interactive Streamlit dashboard.

Live demo: (to be added after deployment)

## Team and ownership
| Member | Owns |
|---|---|
| 1 | src/data.py, src/embed.py (data and embeddings) |
| 2 | src/model.py (BERTopic model) |
| 3 | src/evaluate.py (evaluation) |
| 4 | app/, README, deployment |

## Data contract (files the dashboard reads from artifacts/)
| File | Required columns |
|---|---|
| topic_info.parquet | Topic, Count, Name |
| topics_over_time.parquet | Topic, Frequency, Timestamp |
| docs_topics.parquet | date, headline, topic, x, y |

Topic -1 means outliers. Do not rename columns without telling Member 4.
Check your files before sending: `python scripts/check_data.py`

## Run locally
    pip install -r requirements.txt
    python scripts/make_fake_data.py   (sample data, only needed before real files arrive)
    streamlit run app/streamlit_app.py

## Dataset
Misra, R. (2022). News Category Dataset. arXiv:2209.11429
