import numpy as np, pandas as pd

rng = np.random.default_rng(42)
topics = {
    0: "election_vote_poll_candidate", 1: "cricket_match_team_win",
    2: "climate_warming_energy_carbon", 3: "tech_layoffs_startup_ai",
    4: "movie_film_actor_oscar", 5: "health_covid_vaccine_hospital",
}
heads = {t: [f"{n.split('_')[0].title()} headline number {i}" for i in range(50)]
         for t, n in topics.items()}

info = pd.DataFrame({"Topic": list(topics), "Name": [f"{t}_{n}" for t, n in topics.items()]})
info["Count"] = rng.integers(500, 3000, len(info))
info = pd.concat([pd.DataFrame({"Topic": [-1], "Count": [4000], "Name": ["-1_outliers"]}), info])

months = pd.date_range("2012-01-01", "2022-06-01", freq="3MS")
tot = pd.DataFrame([{"Topic": t, "Words": n, "Frequency": int(rng.integers(5, 120)), "Timestamp": m}
                    for t, n in topics.items() for m in months])

rows = []
for t in topics:
    cx, cy = rng.uniform(-8, 8, 2)
    for i in range(300):
        rows.append({"date": pd.Timestamp("2012-01-01") + pd.Timedelta(days=int(rng.integers(0, 3800))),
                     "category": "FAKE", "headline": heads[t][i % 50], "topic": t,
                     "x": cx + rng.normal(0, 1), "y": cy + rng.normal(0, 1)})
docs = pd.DataFrame(rows)

info.to_parquet("artifacts/topic_info.parquet", index=False)
tot.to_parquet("artifacts/topics_over_time.parquet", index=False)
docs.to_parquet("artifacts/docs_topics.parquet", index=False)
print("Fake data written")
