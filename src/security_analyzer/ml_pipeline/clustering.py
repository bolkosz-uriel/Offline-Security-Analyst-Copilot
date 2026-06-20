"""Attack-pattern clustering with HDBSCAN (Milestone 3).

Once the Isolation Forest (Milestone 2) flags anomalous ``(hostname, hour)``
windows, this module groups those anomalies into *attack patterns* using
density-based clustering. Windows that share a similar signature (e.g. lots of
failed auth from many distinct IPs) land in the same cluster; one-off oddities
become noise (label ``-1``).

Clustering library choice
-------------------------
We use :class:`sklearn.cluster.HDBSCAN`, which ships with the already-installed
scikit-learn. The standalone ``hdbscan`` PyPI package needs a C/Cython build
toolchain and has no reliable Python 3.14 wheel, which would break the
offline-first, install-anywhere goal. scikit-learn's implementation is a
drop-in for our needs (Euclidean density clustering with a ``-1`` noise label)
and adds **no new dependency**.

The flow is fully CPU-bound and offline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

from security_analyzer.config import Settings, get_settings
from security_analyzer.database import get_connection, init_db
from security_analyzer.ml_pipeline.detector import IsolationForestDetector
from security_analyzer.ml_pipeline.features import (
    FEATURE_COLUMNS,
    FeatureTable,
    build_feature_table,
)
from security_analyzer.utils.logging_config import get_logger

logger = get_logger(__name__)

# Noise label produced by HDBSCAN for points that don't belong to any cluster.
NOISE_LABEL = -1

# Default minimum cluster size. HDBSCAN requires at least 2; we keep it small
# because offline log sets can be modest and we still want to surface tight
# attack patterns (e.g. a short brute-force burst spanning a couple of windows).
DEFAULT_MIN_CLUSTER_SIZE = 2


def cluster_feature_matrix(
    matrix: np.ndarray,
    *,
    min_cluster_size: int = DEFAULT_MIN_CLUSTER_SIZE,
    min_samples: int | None = None,
) -> np.ndarray:
    """Cluster anomalous feature windows and return per-row integer labels.

    Parameters
    ----------
    matrix:
        Feature matrix of the anomalous windows, shape ``(n_samples, n_features)``.
    min_cluster_size:
        Smallest grouping HDBSCAN will call a cluster. Anything sparser becomes
        noise (label ``-1``).
    min_samples:
        HDBSCAN's conservativeness knob; defaults to ``min_cluster_size``.

    Returns
    -------
    np.ndarray
        Integer labels of shape ``(n_samples,)`` where ``-1`` marks noise.

    Robustness
    ----------
    HDBSCAN needs a minimum number of samples to form a cluster, so tiny inputs
    are handled gracefully: an empty or single-row matrix (or any input with
    fewer rows than ``min_cluster_size``) returns all ``-1`` instead of raising.
    """

    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)

    n_samples = arr.shape[0]
    effective_min = max(2, int(min_cluster_size))

    # Too few points to form even the smallest cluster -> everything is noise.
    if n_samples < effective_min:
        logger.info(
            "Only %d sample(s) (< min_cluster_size=%d); labeling all as noise.",
            n_samples,
            effective_min,
        )
        return np.full(n_samples, NOISE_LABEL, dtype=int)

    # Standardize so features on different scales (e.g. total_events vs
    # distinct_source_ips) contribute comparably to the distance metric. Guard
    # against zero-variance columns to avoid div-by-zero.
    mean = arr.mean(axis=0)
    std = arr.std(axis=0)
    std = np.where(std == 0.0, 1.0, std)
    scaled = (arr - mean) / std

    from sklearn.cluster import HDBSCAN

    clusterer = HDBSCAN(
        min_cluster_size=effective_min,
        min_samples=min_samples if min_samples is not None else effective_min,
        copy=True,
    )
    labels = clusterer.fit_predict(scaled)
    n_clusters = len({int(label) for label in labels if label != NOISE_LABEL})
    logger.info(
        "HDBSCAN grouped %d window(s) into %d cluster(s) (+ noise).",
        n_samples,
        n_clusters,
    )
    return labels.astype(int)


def describe_cluster(
    label: int, sub_matrix: np.ndarray, columns: list[str]
) -> str:
    """Generate a short human-readable description of a cluster.

    Highlights the feature(s) with the largest average value so an analyst can
    tell brute-force bursts from error storms at a glance.
    """

    count = int(sub_matrix.shape[0])
    if label == NOISE_LABEL:
        return f"Unclustered outliers: {count} anomalous window(s) with no shared pattern."

    means = sub_matrix.mean(axis=0)
    ranked = sorted(
        zip(columns, means), key=lambda pair: pair[1], reverse=True
    )
    top = [f"{name} (avg {value:.1f})" for name, value in ranked[:3] if value > 0]
    signature = ", ".join(top) if top else "no dominant feature"
    return f"Cluster {label}: {count} anomalous window(s); dominant {signature}."


@dataclass
class ClusterRunResult:
    """Summary of an end-to-end clustering run."""

    windows_scored: int
    anomalies_found: int
    n_clusters: int
    n_noise: int
    cluster_ids: list[int] = field(default_factory=list)

    def as_dict(self) -> dict[str, object]:
        return {
            "windows_scored": self.windows_scored,
            "anomalies_found": self.anomalies_found,
            "n_clusters": self.n_clusters,
            "n_noise": self.n_noise,
            "cluster_ids": self.cluster_ids,
        }


def _representative_log_ids(conn) -> dict[tuple[str, str], int]:
    """Map each ``(hostname, window_start)`` window to a representative log id.

    Uses the earliest ``parsed_logs.id`` in the window so each persisted anomaly
    points at a real row (the ``anomalies.parsed_log_id`` FK), which lets the
    incidents endpoint join back to host/timestamp context.
    """

    rows = conn.execute(
        """
        SELECT
            COALESCE(hostname, 'unknown') AS hostname,
            date_trunc('hour', timestamp) AS window_start,
            MIN(id) AS rep_id
        FROM parsed_logs
        GROUP BY 1, 2
        """
    ).fetchall()
    return {(str(r[0]), str(r[1])): int(r[2]) for r in rows}


def run_clustering(
    settings: Settings | None = None,
    *,
    detector: IsolationForestDetector | None = None,
    min_cluster_size: int = DEFAULT_MIN_CLUSTER_SIZE,
) -> ClusterRunResult:
    """Run the full anomaly -> cluster flow and persist the results.

    Steps:
    1. Build ``(hostname, hour)`` feature windows from ``parsed_logs``.
    2. Score every window with the ONNX Isolation Forest detector.
    3. Persist flagged windows to the ``anomalies`` table.
    4. Cluster the anomalous windows' feature vectors with HDBSCAN.
    5. Write one row per cluster (incl. noise) to ``clusters`` with a generated
       description, and stamp each anomaly with its ``cluster_id``.

    The run is idempotent: previous ``anomalies``/``clusters`` rows are cleared
    first so re-running reflects the current data.

    Raises :class:`~security_analyzer.ml_pipeline.detector.ModelNotFoundError`
    (via the detector) when the model has not been trained yet.
    """

    settings = settings or get_settings()
    init_db(settings)

    table: FeatureTable = build_feature_table(settings)
    detector = detector or IsolationForestDetector(settings=settings)
    detector.load()  # raises ModelNotFoundError if untrained

    conn = get_connection(settings)
    try:
        # Idempotent: a clustering run replaces prior anomaly/cluster state.
        conn.execute("DELETE FROM anomalies")
        conn.execute("DELETE FROM clusters")

        if table.is_empty:
            conn.commit()
            return ClusterRunResult(0, 0, 0, 0, [])

        scores, flags = detector.predict_batch(table.matrix)

        rep_map = _representative_log_ids(conn)
        frame_rows = list(table.frame.iter_rows(named=True))

        # Collect the anomalous windows (feature vectors + persisted anomaly ids).
        anomaly_ids: list[int] = []
        anomaly_vectors: list[np.ndarray] = []
        for idx, is_anom in enumerate(flags):
            if not bool(is_anom):
                continue
            row = frame_rows[idx]
            host = str(row.get("hostname", "unknown"))
            window = str(row.get("window_start"))
            parsed_log_id = rep_map.get((host, window))
            if parsed_log_id is None:
                # No representative row found (shouldn't happen); skip safely.
                continue
            new_id = conn.execute(
                """
                INSERT INTO anomalies (parsed_log_id, anomaly_score, is_anomaly)
                VALUES (?, ?, TRUE)
                RETURNING id
                """,
                [parsed_log_id, float(scores[idx])],
            ).fetchone()[0]
            anomaly_ids.append(int(new_id))
            anomaly_vectors.append(table.matrix[idx])

        anomalies_found = len(anomaly_ids)
        if anomalies_found == 0:
            conn.commit()
            return ClusterRunResult(int(table.matrix.shape[0]), 0, 0, 0, [])

        anomaly_matrix = np.vstack(anomaly_vectors)
        labels = cluster_feature_matrix(
            anomaly_matrix, min_cluster_size=min_cluster_size
        )

        # One clusters-table row per distinct label; map label -> cluster_id.
        label_to_cluster_id: dict[int, int] = {}
        for label in sorted({int(label) for label in labels}):
            mask = labels == label
            description = describe_cluster(label, anomaly_matrix[mask], table.columns)
            cluster_id = conn.execute(
                """
                INSERT INTO clusters (cluster_label, description)
                VALUES (?, ?)
                RETURNING id
                """,
                [int(label), description],
            ).fetchone()[0]
            label_to_cluster_id[int(label)] = int(cluster_id)

        # Stamp each anomaly with its cluster_id.
        for anomaly_id, label in zip(anomaly_ids, labels):
            conn.execute(
                "UPDATE anomalies SET cluster_id = ? WHERE id = ?",
                [label_to_cluster_id[int(label)], anomaly_id],
            )

        conn.commit()

        n_noise = int((labels == NOISE_LABEL).sum())
        n_clusters = len([l for l in label_to_cluster_id if l != NOISE_LABEL])
        return ClusterRunResult(
            windows_scored=int(table.matrix.shape[0]),
            anomalies_found=anomalies_found,
            n_clusters=n_clusters,
            n_noise=n_noise,
            cluster_ids=sorted(label_to_cluster_id.values()),
        )
    finally:
        conn.close()


def fetch_incidents(settings: Settings | None = None) -> list[dict[str, object]]:
    """Return clustered anomalies grouped by cluster for the incidents API.

    Each incident is a cluster: its label, generated description, member count,
    and the member anomalies (with host/timestamp context joined from
    ``parsed_logs``).
    """

    settings = settings or get_settings()
    init_db(settings)

    conn = get_connection(settings)
    try:
        cluster_rows = conn.execute(
            """
            SELECT c.id, c.cluster_label, c.description, COUNT(a.id) AS member_count
            FROM clusters c
            LEFT JOIN anomalies a ON a.cluster_id = c.id
            GROUP BY c.id, c.cluster_label, c.description
            ORDER BY (c.cluster_label = ?) ASC, member_count DESC, c.cluster_label ASC
            """,
            [NOISE_LABEL],
        ).fetchall()

        incidents: list[dict[str, object]] = []
        for cluster_id, label, description, member_count in cluster_rows:
            members = conn.execute(
                """
                SELECT
                    a.id,
                    a.parsed_log_id,
                    a.anomaly_score,
                    p.hostname,
                    p.timestamp
                FROM anomalies a
                LEFT JOIN parsed_logs p ON p.id = a.parsed_log_id
                WHERE a.cluster_id = ?
                ORDER BY a.anomaly_score DESC
                """,
                [cluster_id],
            ).fetchall()

            member_list = [
                {
                    "anomaly_id": int(m[0]),
                    "parsed_log_id": int(m[1]) if m[1] is not None else None,
                    "anomaly_score": float(m[2]),
                    "hostname": m[3],
                    "timestamp": m[4].isoformat() if isinstance(m[4], datetime) else m[4],
                }
                for m in members
            ]

            incidents.append(
                {
                    "cluster_id": int(cluster_id),
                    "cluster_label": int(label),
                    "description": description,
                    "count": int(member_count),
                    "is_noise": int(label) == NOISE_LABEL,
                    "members": member_list,
                }
            )
        return incidents
    finally:
        conn.close()
