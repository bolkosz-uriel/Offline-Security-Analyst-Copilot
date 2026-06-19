"""Machine learning pipeline (Milestones 2 & 3).

Implemented (Milestone 2):
- ``features``: feature engineering via DuckDB aggregations.
- ``train``: Isolation Forest training (scikit-learn) -> ONNX export (skl2onnx).
- ``detector``: ONNX Runtime inference using the providers resolved by
  ``utils.hardware`` (GPU-first with CPU fallback).

Upcoming (Milestone 3):
- HDBSCAN clustering of detected anomalies.
"""
