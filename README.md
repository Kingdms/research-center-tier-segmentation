# Research Center Quality Classification

A complete, interview-ready solution for the assignment: exploratory data analysis, feature selection, K-Means clustering, model interpretation, and a FastAPI prediction endpoint.

## What is in this submission

- **EDA notebook**: `EDA_and_Model.ipynb`
- **Training utilities**: `model_utils.py`, `train_model.py`
- **FastAPI app**: `app.py`
- **Saved model artefact**: `cluster_model.pkl`
- **Cluster-labelled dataset**: `clustered_research_centers.csv`
- **Documentation**: `README.md`
- **Bonus containerisation**: `Dockerfile`, `docker-compose.yaml`
- **Saved plots**: `plots/`

---

## Problem framing

There is no labelled target column such as `qualityTier` in the source data. That makes this an **unsupervised learning** problem, not a supervised classification task.

The assignment asks us to segment research centers into three business-friendly categories:

- **Premium**
- **Standard**
- **Basic**

Because the features are numeric and the business goal is segmentation into a small number of groups, **K-Means clustering** is an appropriate baseline model.

---

## Dataset used

The provided dataset contains **50 research centers** and **10 original columns**.

### Modelling features selected

```python
[
    "internalFacilitiesCount",
    "hospitals_10km",
    "pharmacies_10km",
    "facilityDiversity_10km",
    "facilityDensity_10km",
]
```

### Why these features

These five variables best describe the two quality dimensions that matter most:

1. **internal capability**
   - `internalFacilitiesCount`

2. **external healthcare ecosystem access**
   - `hospitals_10km`
   - `pharmacies_10km`
   - `facilityDiversity_10km`
   - `facilityDensity_10km`

### Why other columns were not used for clustering

- `researchCenterId` and `researchCenterName` are identifiers, not predictive signals
- `city` is useful for reporting and interpretation, but not ideal as a direct clustering input here
- `latitude` and `longitude` describe location, but they do not directly represent quality

---

## What I did

## 1) Loaded and validated the data

I first checked:

- shape
- missing values
- data types
- descriptive statistics

### Findings

- Dataset shape: **50 rows × 10 columns**
- Missing values in selected features: **none**
- The dataset is clean and ready for modelling without imputation

---

## 2) Performed exploratory data analysis

The goal of the EDA was to understand distributions, relationships, and whether the data showed any natural grouping before fitting K-Means.

### EDA visuals created

#### Internal facilities distribution
![Internal facilities histogram](plots/hist_internal_facilities.png)

#### Nearby hospitals vs pharmacies
![Hospitals vs pharmacies scatter](plots/scatter_hospitals_vs_pharmacies.png)

#### Correlation heatmap
![Correlation heatmap](plots/correlation_heatmap.png)

#### Average feature values by tier
![Tier feature profile](plots/tier_feature_profile.png)

#### Quality tier counts by city
![City tier distribution](plots/city_tier_distribution.png)

### Key EDA insights

- Centers with stronger internal facilities usually also have better nearby healthcare support.
- The selected features are strongly positively correlated in this synthetic dataset.
- The data appears to follow a broad **low → medium → high quality gradient**, which supports the use of 3 clusters.

### Correlation matrix

|                         |   internalFacilitiesCount |   hospitals_10km |   pharmacies_10km |   facilityDiversity_10km |   facilityDensity_10km |
|:------------------------|--------------------------:|-----------------:|------------------:|-------------------------:|-----------------------:|
| internalFacilitiesCount |                      1    |             0.88 |              0.89 |                     0.9  |                   0.9  |
| hospitals_10km          |                      0.88 |             1    |              0.8  |                     0.85 |                   0.87 |
| pharmacies_10km         |                      0.89 |             0.8  |              1    |                     0.83 |                   0.83 |
| facilityDiversity_10km  |                      0.9  |             0.85 |              0.83 |                     1    |                   0.87 |
| facilityDensity_10km    |                      0.9  |             0.87 |              0.83 |                     0.87 |                   1    |

A practical reading of this matrix is that the synthetic data has been designed so that stronger centers tend to score well across several connected dimensions at once.

---

## 3) Standardised the features

I applied **StandardScaler** before clustering.

### Why this matters

K-Means is distance-based. If we skip scaling:

- raw counts like `internalFacilitiesCount`
- and smaller-range values like `facilityDiversity_10km`

would not contribute equally to the Euclidean distance calculation.

Scaling makes the clustering fairer and more stable.

---

## 4) Trained K-Means

### Configuration

- **Algorithm**: K-Means
- **Number of clusters**: 3
- **Random state**: 42
- **n_init**: 20

### Why `k = 3`

The business requirement is explicitly to produce three tiers:

- `Premium`
- `Standard`
- `Basic`

I still checked a few nearby values of `k` to confirm the quality trade-off.

### Silhouette score comparison

|   k |   silhouette_score |
|----:|-------------------:|
|   2 |             0.6034 |
|   3 |             0.5519 |
|   4 |             0.4423 |
|   5 |             0.3408 |

### Interpretation

- `k = 2` gives the highest silhouette score, which means the data could also be split into a simple low/high grouping.
- I still selected **`k = 3`** because the assignment requires **three business tiers**, and the `k = 3` solution remains strong and interpretable.
- The `k = 3` silhouette score of **0.5519** is still a good result for a small synthetic dataset.

---

## 5) Mapped raw clusters to business tiers

An important implementation detail is that **K-Means cluster IDs are arbitrary**.

For example, cluster `0` is not automatically “Premium” or “Basic”.  
So I mapped cluster IDs to business labels by ranking the cluster centroids from lowest to highest average standardized score:

- lowest centroid score → `Basic`
- middle centroid score → `Standard`
- highest centroid score → `Premium`

### Final mapping used

```python
{2: 'Basic', 0: 'Standard', 1: 'Premium'}
```

That means:

- cluster `1` → `Premium`
- cluster `0` → `Standard`
- cluster `2` → `Basic`

This is safer than hard-coding tier names to raw cluster IDs.

---

## 6) Interpreted the model output

### Average feature values by quality tier

| qualityTier   |   internalFacilitiesCount |   hospitals_10km |   pharmacies_10km |   facilityDiversity_10km |   facilityDensity_10km |
|:--------------|--------------------------:|-----------------:|------------------:|-------------------------:|-----------------------:|
| Premium       |                     9.529 |            3.471 |             4.118 |                    0.85  |                  0.537 |
| Standard      |                     4.941 |            1.529 |             2.059 |                    0.56  |                  0.29  |
| Basic         |                     2.312 |            0.5   |             0.438 |                    0.279 |                  0.125 |

### What this means

- **Premium** centers have the highest average internal capability and the strongest nearby healthcare access.
- **Standard** centers sit in the middle on nearly every selected feature.
- **Basic** centers consistently have the lowest scores across the same variables.

This makes the clustering output easy to explain to a non-technical stakeholder.

### Tier counts

- Premium: **17**
- Standard: **17**
- Basic: **16**

The clusters are also nicely balanced, which is useful for interpretation.

---

## 7) Looked at geography for business interpretation

I also checked how the predicted tiers are distributed by city.

| city   |   Premium |   Standard |   Basic |
|:-------|----------:|-----------:|--------:|
| City 1 |         4 |          6 |       1 |
| City 2 |         2 |          2 |       2 |
| City 3 |         4 |          5 |       5 |
| City 4 |         4 |          1 |       5 |
| City 5 |         3 |          3 |       3 |

### Geographic takeaway

- Premium centers are spread across multiple cities rather than concentrated in only one place.
- City is helpful for reporting and regional planning.
- The clustering itself is being driven by facility/access signals, not by a city label.

---

## 8) Built the FastAPI endpoint

I created a small FastAPI service with:

- `GET /` → healthcheck
- `POST /predict` → predict a quality tier from the five selected inputs

### Example request

```json
{
  "internalFacilitiesCount": 9,
  "hospitals_10km": 3,
  "pharmacies_10km": 2,
  "facilityDiversity_10km": 0.82,
  "facilityDensity_10km": 0.45
}
```

### Example response

```json
{
  "predictedCluster": 1,
  "predictedCategory": "Premium",
  "usedFeatures": [
    "internalFacilitiesCount",
    "hospitals_10km",
    "pharmacies_10km",
    "facilityDiversity_10km",
    "facilityDensity_10km"
  ]
}
```

### Why the API is structured this way

- **Pydantic** validates the incoming payload
- the service loads a saved artefact if it exists
- if the artefact is missing, it can train from the CSV automatically
- the response returns both the raw cluster ID and the mapped business label

That makes the app easy to run locally and easy to explain in an interview.

---

## Project structure

```text
research-center-assignment/
├── research_centers.csv
├── clustered_research_centers.csv
├── cluster_model.pkl
├── EDA_and_Model.ipynb
├── app.py
├── model_utils.py
├── train_model.py
├── requirements.txt
├── README.md
├── Dockerfile
├── docker-compose.yaml
├── .gitignore
├── .dockerignore
└── plots/
    ├── hist_internal_facilities.png
    ├── scatter_hospitals_vs_pharmacies.png
    ├── correlation_heatmap.png
    ├── tier_feature_profile.png
    └── city_tier_distribution.png
```

---

## How to run locally

## 1) Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate
```

On Windows:

```bash
venv\Scripts\activate
```

## 2) Install dependencies

```bash
pip install -r requirements.txt
```

## 3) Train the model

```bash
python train_model.py
```

This creates:

- `cluster_model.pkl`
- `clustered_research_centers.csv`

## 4) Start the API

```bash
uvicorn app:app --reload
```

## 5) Open the interactive docs

```text
http://127.0.0.1:8000/docs
```

---

## How to run with Docker

```bash
docker compose up --build
```

Then open:

```text
http://127.0.0.1:8000/docs
```

---

## Files to use when presenting the solution

### `EDA_and_Model.ipynb`
Best for explaining:
- how you explored the data
- why the features were chosen
- why scaling was necessary
- how cluster labels were converted into business tiers

### `model_utils.py`
Best for explaining:
- clean separation of concerns
- reproducible training logic
- saving and loading model artefacts
- writing more production-friendly code than placing everything in one notebook

### `app.py`
Best for explaining:
- schema validation
- prediction flow
- how the model artefact is used at inference time
- why the response returns an interpretable business label

---

## Strong interview talking points

### Why clustering is appropriate
Because the original data has no labelled target variable for quality. We are segmenting the data, not learning from known labels.

### Why scaling is necessary
K-Means uses Euclidean distance, so feature scale directly affects the result.

### Why the cluster-to-tier mapping matters
K-Means does not know what “Premium” means. The business labels must be derived from the cluster characteristics.

### One limitation of this solution
The dataset is small and synthetic, so this should be treated as a strong proof of approach rather than a production benchmark.

### How I would improve it with real data
- collect more records
- validate tiers with domain experts
- test other clustering methods such as hierarchical clustering or Gaussian mixtures
- add richer access and capacity features
- introduce monitoring, drift checks, and scheduled retraining
- version the model artefact and add automated tests

### How to commercialise and scale it
- deploy as a containerised service
- integrate it into a regular data refresh pipeline
- support both real-time and batch scoring
- expose results in a planning dashboard
- store predictions for auditing and performance review

---

## Final summary

This solution was designed to be:

- **clear**
- **explainable**
- **reproducible**
- **easy to demo in an interview**

It includes the full workflow from EDA to API deployment, and the README explains both **what was done** and **why it was done**.
