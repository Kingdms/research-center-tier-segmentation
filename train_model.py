from pathlib import Path

import pandas as pd

from model_utils import load_dataset, train_model, save_artifact


def main() -> None:
    df = load_dataset()
    artifact = train_model(df)

    df["cluster"] = artifact["labels"]
    df["qualityTier"] = df["cluster"].map(artifact["cluster_to_tier"])

    save_artifact(artifact, Path("cluster_model.pkl"))
    df.to_csv("clustered_research_centers.csv", index=False)

    print("Training complete.")
    print(f"Silhouette score: {artifact['silhouette_score']:.4f}")
    print("Cluster to tier mapping:", artifact["cluster_to_tier"])


if __name__ == "__main__":
    main()
