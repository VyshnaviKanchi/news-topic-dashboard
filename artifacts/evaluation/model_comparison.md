# Model Comparison

All models are evaluated on the same cleaned news dataset. Higher c_v coherence and topic diversity are generally preferable; these metrics should also be checked against human interpretation.

| Model | Topics evaluated | Mean c_v coherence | Topic diversity |
|---|---:|---:|---:|
| LDA | 82 | 0.3399 | 0.9817 |
| NMF | 82 | 0.4583 | 0.7244 |
| BERTopic | 82 | 0.5053 | 0.8475 |
