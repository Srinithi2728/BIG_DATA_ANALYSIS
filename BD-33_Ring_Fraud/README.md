# BD-33: Streaming Graph Features and Classifier for Ring-Level Fraud

Spark Structured Streaming, GraphFrames, MLlib and MongoDB.
Base paper: Jiang et al., Spade, PVLDB 17(12), 2024.

## Results (F1)
| Data | Without our graph features | With them |
|---|---|---|
| Synthetic UPI (fresh seed) | 0.477 | 0.859 |
| Elliptic (local features) | 0.700 | 0.709 |
| Elliptic (all 165 features) | 0.751 | 0.730 |
| PaySim | 0.309 | 0.192 |

## Run order (from this folder)
1. src/generate_upi.py, make_stream.py, stream_features.py, stream_dense.py, stream_neighbour.py, train.py
2. In fresh/ (create fresh/data and fresh/results): generate_upi_fresh.py, make_stream.py, stream_features.py, stream_dense.py, stream_neighbour.py, evaluate.py
3. Start MongoDB, then stream_alerts.py and eval_alerts.py
4. Elliptic: elliptic_stream.py, elliptic_train.py
5. PaySim: paysim_stream.py, paysim_train.py

Needs Java 17 and Python 3.11. Datasets are not included: place Elliptic in
data/elliptic and PaySim in data/paysim.
