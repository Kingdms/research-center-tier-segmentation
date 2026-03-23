from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pandas as pd

from model_utils import load_or_train_artifact


artifact = load_or_train_artifact()
model = artifact["model"]
scaler = artifact["scaler"]
selected_features = artifact["selected_features"]
cluster_to_tier = artifact["cluster_to_tier"]


app = FastAPI(
    title="Research Center Quality Classifier",
    description="Classifies research centers into Premium, Standard, or Basic tiers using K-Means clustering.",
    version="1.0.0",
)


class ResearchCenterInput(BaseModel):
    internalFacilitiesCount: float = Field(..., ge=0, description="Number of internal facilities")
    hospitals_10km: float = Field(..., ge=0, description="Hospitals within 10km")
    pharmacies_10km: float = Field(..., ge=0, description="Pharmacies within 10km")
    facilityDiversity_10km: float = Field(..., ge=0, le=1, description="Nearby facility diversity index")
    facilityDensity_10km: float = Field(..., ge=0, description="Nearby facility density index")


@app.get("/")
def healthcheck() -> dict:
    return {
        "message": "Research Center Quality Classifier is running.",
        "available_endpoints": ["/predict", "/docs"],
    }


@app.post("/predict")
def predict_quality(data: ResearchCenterInput) -> dict:
    """
    Predict the quality tier for a new research center.

    Note:
    In K-Means, the raw cluster ID is not inherently meaningful.
    The API also returns the mapped business label for interpretability.
    """
    try:
        payload = data.model_dump()
        input_df = pd.DataFrame([payload])[selected_features]
        X_scaled = scaler.transform(input_df)

        cluster_label = int(model.predict(X_scaled)[0])
        tier = cluster_to_tier.get(cluster_label, "Unknown")

        return {
            "predictedCluster": cluster_label,
            "predictedCategory": tier,
            "usedFeatures": selected_features,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
