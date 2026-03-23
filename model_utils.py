from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

ARTIFACT_PATH = Path("cluster_model.pkl")
DATA_PATH = Path("research_centers.csv")

SELECTED_FEATURES = [
    "internalFacilitiesCount",
    "hospitals_10km",
    "pharmacies_10km",
    "facilityDiversity_10km",
    "facilityDensity_10km",
]


def load_dataset(csv_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the assignment dataset from disk."""
    return pd.read_csv(csv_path)


def train_model(df: pd.DataFrame) -> Dict:
    """
    Train the clustering pipeline and derive a business-friendly tier mapping.

    The K-Means cluster numbers are arbitrary, so tiers are assigned by sorting
    cluster centroids from lowest to highest average standardized score.
    """
    X = df[SELECTED_FEATURES].copy()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = KMeans(n_clusters=3, random_state=42, n_init=20)
    labels = model.fit_predict(X_scaled)

    silhouette = silhouette_score(X_scaled, labels)

    centroid_scores = model.cluster_centers_.mean(axis=1)
    sorted_clusters = centroid_scores.argsort()

    cluster_to_tier = {
        int(sorted_clusters[0]): "Basic",
        int(sorted_clusters[1]): "Standard",
        int(sorted_clusters[2]): "Premium",
    }

    return {
        "model": model,
        "scaler": scaler,
        "selected_features": SELECTED_FEATURES,
        "cluster_to_tier": cluster_to_tier,
        "silhouette_score": float(silhouette),
        "centroid_scores": {int(i): float(score) for i, score in enumerate(centroid_scores)},
        "labels": labels,
    }


def save_artifact(artifact: Dict, artifact_path: Path = ARTIFACT_PATH) -> None:
    """Persist model artefacts needed by the API."""
    payload = {k: v for k, v in artifact.items() if k != "labels"}
    joblib.dump(payload, artifact_path)


def load_or_train_artifact(
    artifact_path: Path = ARTIFACT_PATH,
    csv_path: Path = DATA_PATH,
) -> Dict:
    """
    Load the saved model if it exists; otherwise train a fresh one.

    This makes the API easier to run locally without a separate build step.
    """
    if artifact_path.exists():
        return joblib.load(artifact_path)

    df = load_dataset(csv_path)
    artifact = train_model(df)
    save_artifact(artifact, artifact_path)
    return {k: v for k, v in artifact.items() if k != "labels"}
