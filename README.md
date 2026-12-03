<div align="center">

# 🎬 Netflix Content Intelligence & Machine Learning Portfolio

**End-to-End Machine Learning Suite · Auspify Technologies 4-Week ML Internship Program**

[![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebooks-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](https://jupyter.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8.0-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-2.3.3-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Tasks Completed](https://img.shields.io/badge/Tasks%20Completed-6%20%2F%206%20(100%25)-2EA44F?style=for-the-badge)](#)
[![Internship](https://img.shields.io/badge/Auspify%20Technologies-ML%20Internship-0A66C2?style=for-the-badge)](#-author--acknowledgments)

*A complete 6-module machine learning portfolio analyzing **8,790 Netflix titles** across content-based recommendation, binary & multi-class classification, unsupervised customer/catalog segmentation, time-trend forecasting, and automated business intelligence.*

[Overview](#-project-overview) • [Architecture](#-end-to-end-pipeline-architecture) • [Dataset](#-dataset-overview) • [Task Deep-Dives](#-detailed-task-breakdown) • [Benchmarks](#-model-performance-summary) • [Setup](#-getting-started) • [Author](#-author--acknowledgments)

</div>

---

## 📌 Project Overview

This repository contains the complete **Machine Learning Internship Portfolio** developed by **[Bhumi Virani](https://github.com/bhumivirani070625-ux)** during the **4-Week Practical Machine Learning Internship Program** at **Auspify Technologies**.

While the internship completion requirement specifies completing **any 4 out of 6 tasks**, **all 6 tasks across Easy, Medium, and Advanced tiers** have been implemented, executed, visualized, and documented end-to-end on a shared Netflix catalog dataset (`Dataset.csv`).

### 🎯 What This Project Solves

| # | Task Module | Level | ML Paradigm | Core Objective | Key Result / Output |
| :-: | :--- | :---: | :--- | :--- | :--- |
| **1** | [Netflix Recommendation System](./Task_1_Netflix_Recommendation_System.ipynb.ipynb) | Easy | NLP & Similarity | Suggest top-5 similar titles from metadata | TF-IDF `(8790, 6643)` + Cosine Similarity (`0.856` top match for *Ganglands*) |
| **2** | [Content Type Prediction Model](./Task_2_Content_Type_Prediction.ipynb) | Easy | Binary Classification | Predict `Movie` vs. `TV Show` without duration leakage | **99.37%** test accuracy (`LogisticRegression`) |
| **3** | [Audience Rating Classification](./Task_3_Audience_Rating_Classification.ipynb) | Medium | Multi-Class Classification | Predict maturity rating across **14 classes** | **52.33%** test accuracy (`RandomForestClassifier`) |
| **4** | [Netflix Content Segmentation](./Task_4_Netflix%20Content%20Segmentation.ipynb) | Medium | Unsupervised Clustering | Discover structural catalog groups via K-Means + PCA | **4 distinct clusters** validated via Elbow curve |
| **5** | [Netflix Trend Forecasting Model](./Task_5_%20Netflix%20Trend%20Forecasting%20Model.ipynb) | Advanced | Time-Trend Regression | Forecast future annual catalog additions (`2027–2032`) | `LinearRegression` R² = 0.75 (in-sample) / `RandomForestRegressor` R² = 0.77 (test) |
| **6** | [Content Success Analytics Engine](./Task_6_Netflix%20Content%20Success%20Analytics%20Engine.ipynb) | Advanced | Full ML & BI Pipeline | Feature engineering, multi-model rating classification, clustering, BI & model export | **52.50%** accuracy (`RandomForest`, balanced), 2×2 dashboard & `.pkl` exports |

> [!NOTE]
> **Repository Scope:** This project is implemented entirely as reproducible Jupyter Notebooks (`nbformat 4.5`, Python `3.13.5`) with inline analytical visualizations and serialized model artifacts exported by Task 6. There is currently no separate web frontend or live UI deployment in this repository—see the [Future Enhancements](#-future-enhancements) section for plans to wrap these exported artifacts into an interactive Streamlit dashboard.

---

## 🏗️ End-to-End Pipeline Architecture

All six notebooks ingest the unified Netflix metadata catalog (`Dataset.csv`) and progress from exploratory data analysis and NLP recommendation through supervised classification, unsupervised segmentation, historical trend modeling, and production-ready model serialization:

```mermaid
flowchart LR
    DATA[("Dataset.csv<br/>8,790 Titles × 10 Columns")]

    DATA --> T1["Task 1: Recommendation<br/>TF-IDF + Cosine Similarity"]
    DATA --> T2["Task 2: Type Prediction<br/>ColumnTransformer + LogReg / DT / RF"]
    DATA --> T3["Task 3: Rating Classification<br/>14-Class One-Hot + RF / DT"]
    DATA --> T4["Task 4: Content Segmentation<br/>StandardScaler + KMeans (k=4) + PCA"]
    DATA --> T5["Task 5: Trend Forecasting<br/>Annual Aggregation + LinReg / RF"]
    DATA --> T6["Task 6: Analytics Engine<br/>8 Engineered Features + ML + Clustering"]

    T1 --> O1["Top-5 Similar Titles<br/>& Bar Visualization"]
    T2 --> O2["99.37% Binary Classifier<br/>& Confusion Matrix"]
    T3 --> O3["52.33% 14-Class Model<br/>& Rating Distribution"]
    T4 --> O4["4 Catalog Clusters<br/>& 2D PCA Scatter Plot"]
    T5 --> O5["2027–2032 Forecasts<br/>& Trend Comparison"]
    T6 --> O6["BI Insights + 2×2 Dashboard<br/>& Exported .pkl / .csv Artifacts"]
```

---

## 📁 Repository Structure

```text
Auspify-ML-Internship/
├── Dataset.csv                                              # Shared Netflix dataset (8,790 records × 10 columns, 1.02 MB)
├── README.md                                                # Comprehensive project documentation
├── Task_1_Netflix_Recommendation_System.ipynb.ipynb         # Task 1: Content-based TF-IDF & Cosine Similarity engine
├── Task_2_Content_Type_Prediction.ipynb                     # Task 2: Movie vs. TV Show binary classification pipeline
├── Task_3_Audience_Rating_Classification.ipynb              # Task 3: 14-class audience maturity rating prediction
├── Task_4_Netflix Content Segmentation.ipynb                # Task 4: K-Means clustering (k=4) & PCA visualization
├── Task_5_ Netflix Trend Forecasting Model.ipynb            # Task 5: Historical trend modeling & 2027–2032 projection
└── Task_6_Netflix Content Success Analytics Engine.ipynb    # Task 6: Feature engineering, model benchmarking, BI & exports
```

<details>
<summary><strong>Artifacts Generated Locally When Running Task 6</strong> (click to expand)</summary>

Executing `Task_6_Netflix Content Success Analytics Engine.ipynb` generates six persistent files in the working directory:
- `Netflix_Best_Model.pkl` — Serialized winning `Pipeline` (`ColumnTransformer` + `RandomForestClassifier`)
- `Netflix_Clustering_Model.pkl` — Serialized `KMeans(n_clusters=4)` segmentation model
- `Netflix_Scaler.pkl` — Fitted `StandardScaler` for the 7 numeric clustering features
- `Netflix_Cleaned_Dataset.csv` — Enriched dataset (`8,790 rows × 19 columns`, including engineered features & `content_cluster`)
- `Netflix_Model_Results.csv` — Model accuracy comparison table
- `Netflix_Final_Dashboard.png` — High-resolution (`300 dpi`) 2×2 executive summary figure

</details>

---

## 📊 Dataset Overview

All models operate on `Dataset.csv` (`1.02 MB`), a clean, structured snapshot of the Netflix catalog containing **`8,790` titles** across **`10` columns** with **`0` null values** (`686.8+ KB` in memory).

### Schema & Column Profile

| Column | Data Type | Non-Null Count | Sample Values / Notes |
| :--- | :---: | :---: | :--- |
| `show_id` | `object` | 8,790 | Unique catalog identifier (`s1`, `s3`, `s6`, `s14`, `s8`) |
| `type` | `object` | 8,790 | Binary format: **Movie** (`6,126` · 69.69%) / **TV Show** (`2,664` · 30.31%) |
| `title` | `object` | 8,790 | Title name (e.g., *Dick Johnson Is Dead*, *Ganglands*, *Midnight Mass*) |
| `director` | `object` | 8,790 | Director(s); placeholder `"Not Given"` used when unavailable |
| `country` | `object` | 8,790 | Production country/countries (e.g., `United States`, `India`, `United Kingdom`, `"Not Given"`) |
| `date_added` | `object` | 8,790 | Date added to Netflix (`M/D/YYYY`, spanning `2008` through `9/25/2021`) |
| `release_year` | `int64` | 8,790 | Original release year (`min=1925`, `median=2017`, `mean=2014.18`, `max=2021`) |
| `rating` | `object` | 8,790 | **14 maturity ratings** (`TV-MA`, `TV-14`, `TV-PG`, `R`, `PG-13`, `TV-Y7`, etc.) |
| `duration` | `object` | 8,790 | Runtime in minutes for Movies (`90 min`) or season count for TV Shows (`1 Season`) |
| `listed_in` | `object` | 8,790 | Comma-separated genre tags (e.g., `Documentaries`, `Dramas, International Movies`) |

### Key Catalog Statistics Discovered (EDA)

- **Catalog Mix:** `69.7%` Movies (`6,126`) vs. `30.3%` TV Shows (`2,664`).
- **Top 5 Genres (exploded):** `International Movies` (`2,752`), `Dramas` (`2,426`), `Comedies` (`1,674`), `International TV Shows` (`1,349`), `Documentaries` (`869`).
- **Top Content-Producing Countries (exploded):** `United States` (`3,240`), `India` (`1,057`), `United Kingdom` (`638`), `Pakistan` (`421`), alongside `287` `"Not Given"` entries.
- **Peak Release Years:** `2018` (`1,146` titles), `2019` (`1,030`), `2017` (`1,030`), `2020` (`953`), `2016` (`901`).
- **Peak Catalog Additions (`date_added`):** `2019` (`2,016` titles added), `2020` (`1,879`), `2018` (`1,648`), `2021` (`1,498` partial year through Sept).
- **Dominant Maturity Ratings:** `TV-MA` (`3,205` · 36.5%) and `TV-14` (`2,157` · 24.5%) account for **61.0%** of the entire catalog.

---

## 🔍 Detailed Task Breakdown

### Task 1: Netflix Content Recommendation System (`Easy`)
> **Notebook:** [`Task_1_Netflix_Recommendation_System.ipynb.ipynb`](./Task_1_Netflix_Recommendation_System.ipynb.ipynb)

Builds a **content-based recommender system** that matches titles based on metadata similarity without requiring user viewing history.

- **Feature Construction:** Combines six metadata attributes per title into a unified text representation:
  ```python
  df['features'] = (
      df['listed_in'] + ' ' + df['director'] + ' ' +
      df['country'] + ' ' + df['type'] + ' ' +
      df['rating'] + ' ' + df['release_year'].astype(str)
  )
  ```
- **Vectorization & Similarity:** Applies `TfidfVectorizer(stop_words='english')`, yielding a `(8790, 6643)` sparse TF-IDF matrix. Inside `recommend(title)`, 1-vs-all `cosine_similarity` is computed dynamically (avoiding storing a full `8790 × 8790` dense matrix in memory).
- **API Behavior:** `recommend(title)` performs a case-insensitive exact match on `title`, excludes the queried title itself, and returns a DataFrame with the top 5 recommendations (`Title`, `Genre`, `Similarity Score`).
- **Verified Query Output (`recommend("Ganglands")`):**

| Rank | Recommended Title | Genre (`listed_in`) | Cosine Similarity |
| :-: | :--- | :--- | :-: |
| 1 | `Sentinelle` | Action & Adventure, Dramas, International Movies | **0.856** |
| 2 | `Earth and Blood` | Dramas, International Movies, Thrillers | **0.734** |
| 3 | `Lupin` | Crime TV Shows, International TV Shows, TV Action & Adventure | **0.703** |
| 4 | `Crime Time` | Crime TV Shows, International TV Shows, TV Action & Adventure | **0.644** |
| 5 | `Q-Force` | Crime TV Shows, TV Action & Adventure, TV Comedies | **0.580** |

  - **Evaluation Metrics:** Total Recommendations: `5` · Average Score: `0.703` · Highest: `0.856` · Lowest: `0.580`.
  - **Visualization:** Horizontal Seaborn bar chart (`Top 5 Netflix Recommendations`).

---

### Task 2: Content Type Prediction Model (`Easy`)
> **Notebook:** [`Task_2_Content_Type_Prediction.ipynb`](./Task_2_Content_Type_Prediction.ipynb)

Predicts whether a catalog entry is a **`Movie`** (`6,126`) or **`TV Show`** (`2,664`) using metadata features **without** relying on `duration` (which directly encodes `"min"` vs. `"Season"`).

- **Features Selected:** `country`, `release_year`, `rating`, `listed_in` (`show_id`, `title`, `director`, `date_added`, and `duration` excluded).
- **Preprocessing (`ColumnTransformer` + `Pipeline`):**
  - Categorical (`country`, `rating`, `listed_in`): `SimpleImputer(strategy='most_frequent')` → `OneHotEncoder(handle_unknown='ignore')`
  - Numerical (`release_year`): `SimpleImputer(strategy='median')`
- **Data Split:** Stratified 80/20 split (`test_size=0.2`, `random_state=42`, `stratify=y`) → `7,032` train / `1,758` test samples.
- **Model Results:**
  - **Logistic Regression** (`max_iter=3000`): **`99.37%`** accuracy *(top performer)*
  - **Decision Tree** (`random_state=42`): **`98.81%`** accuracy
  - **Random Forest** (`random_state=42`): **`96.93%`** accuracy (`Movie` F1: `0.98`, `TV Show` F1: `0.95`, Weighted Avg F1: `0.97`)
- **Sample Inference Test:** Input `{country: 'India', release_year: 2022, rating: 'TV-14', listed_in: 'Comedies'}` → Predicted **`Movie`**.
- **Visualization:** 2×2 `Confusion Matrix` heatmap (`sns.heatmap`, `cmap='Blues'`).

> [!TIP]
> **Why Accuracy Is ~97–99% Even Without `duration`:** Netflix's `listed_in` category labels explicitly carry format cues (e.g., `"TV Dramas"`, `"Crime TV Shows"` vs. `"Independent Movies"`, `"Comedies"`), enabling linear and tree models to separate Movies from TV Shows cleanly.

---

### Task 3: Netflix Audience Rating Classification (`Medium`)
> **Notebook:** [`Task_3_Audience_Rating_Classification.ipynb`](./Task_3_Audience_Rating_Classification.ipynb)

Predicts the content maturity rating (`rating`) across all **14 distinct rating categories** present in `Dataset.csv`.

- **Target Distribution (14 Classes):**
  - Major classes: `TV-MA` (`3,205`), `TV-14` (`2,157`), `TV-PG` (`861`), `R` (`799`), `PG-13` (`490`), `TV-Y7` (`333`), `TV-Y` (`306`), `PG` (`287`), `TV-G` (`220`)
  - Rare classes: `NR` (`79`), `G` (`41`), `TV-Y7-FV` (`6`), `NC-17` (`3`), `UR` (`3`)
- **Features & Encoding:** `['type', 'release_year', 'listed_in', 'duration', 'country']` encoded via `pd.get_dummies`, split 80/20 (`test_size=0.2`, `random_state=42`).
- **Model Results:**
  - **Random Forest** (`n_estimators=100`, `random_state=42`): **`52.33%`** accuracy
  - **Decision Tree** (`criterion='gini'`, `random_state=42`): **`46.87%`** accuracy
- **Visualizations:** Horizontal countplot of all 14 rating frequencies (`netflix rating`) and side-by-side accuracy comparison bar chart (`accuracy comparison`).

---

### Task 4: Netflix Content Segmentation (`Medium`)
> **Notebook:** [`Task_4_Netflix Content Segmentation.ipynb`](./Task_4_Netflix%20Content%20Segmentation.ipynb)

Applies unsupervised learning to uncover natural groupings across Netflix's 8,790 titles.

- **Feature Preparation & Scaling:**
  - Extracts `duration_num` (leading numeric value from `duration` — minutes for Movies, seasons for TV Shows).
  - Encodes `type` and `rating` via category codes alongside `release_year` and `duration_num`.
  - Standardizes all 4 features with `StandardScaler`.
- **Optimal `k` Selection & Clustering:**
  - Evaluates K-Means inertia for `k = 1..10` via the **Elbow Method**, identifying **`k = 4`** as the elbow bend.
  - Fits `KMeans(n_clusters=4, random_state=42, n_init=10)` and projects onto 2 dimensions with `PCA(n_components=2)` for visualization.
- **Discovered Catalog Segments:**

| Cluster | Title Count | Content Breakdown | Mean Release Year | Mean `duration_num` | Segment Interpretation |
| :-: | :-: | :--- | :-: | :-: | :--- |
| **Cluster 0** | `487` | 472 Movies · 15 TV Shows | `1985.33` | `112.25` | **Classic / Legacy Catalog** (older films & early series) |
| **Cluster 1** | `2,649` | 0 Movies · 2,649 TV Shows | `2016.89` | `1.75` | **Modern TV Series** (1–2+ season shows) |
| **Cluster 2** | `2,906` | 2,906 Movies · 0 TV Shows | `2016.60` | `90.77` | **Modern Standard Movies** (~91 min average runtime) |
| **Cluster 3** | `2,748` | 2,748 Movies · 0 TV Shows | `2014.14` | `106.13` | **Recent Feature-Length Films** (~106 min average runtime) |

- **Visualizations:** `elbow method` curve (`k = 1..10`) and `netflix title clustering` 2D PCA scatter plot (`pca com1` vs. `pca com2`).

---

### Task 5: Netflix Trend Forecasting Model (`Advanced`)
> **Notebook:** [`Task_5_ Netflix Trend Forecasting Model.ipynb`](./Task_5_%20Netflix%20Trend%20Forecasting%20Model.ipynb)

Analyzes historical catalog growth using `date_added` timestamps and models future annual additions.

- **Time-Series Aggregation:** Parses `date_added` to `datetime`, aggregating annual additions from **`2008` to `2021`** (`14` annual observations totaling `8,790` titles):
  - Early ramp: `2008` (`2`) → `2015` (`82`) → `2016` (`426`) → `2017` (`1,185`) → `2018` (`1,648`) → **Peak `2019` (`2,016`)** → `2020` (`1,879`) → `2021` (`1,498`, partial-year snapshot).
- **Models Evaluated:**
  - **Linear Regression** (`LinearRegression()`):
    - Full-sample (`n=14`): `MAE = 346.07` · `MSE = 152,343.23` · `R² = 0.7528`
    - 80/20 Split (`random_state=42`): **`R² = 0.5358`** (`0.54`)
  - **Random Forest Regressor** (`n_estimators=100`, `random_state=42`):
    - Full-sample (`n=14`): `MAE = 43.74` · `MSE = 5,585.75` · `R² = 0.9909`
    - 80/20 Split (`random_state=42`): **`R² = 0.7710`** (`0.77`)
- **2027–2032 Linear Trend Projections (`LinearRegression`):**

| Forecast Year | 2027 | 2028 | 2029 | 2030 | 2031 | 2032 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Projected Titles Added** | `2,740.16` | `2,909.15` | `3,078.13` | `3,247.12` | `3,416.10` | `3,585.09` |

- **Visualizations:** Historical annual release trend line plot (`2008–2021`) and `Actual` vs. `Predicted` (`2027–2032`) forecast plot.

---

### Task 6: Netflix Content Success Analytics Engine (`Advanced`)
> **Notebook:** [`Task_6_Netflix Content Success Analytics Engine.ipynb`](./Task_6_Netflix%20Content%20Success%20Analytics%20Engine.ipynb)

Combines **feature engineering, exploratory analytics, class-balanced multi-model classification, K-Means segmentation, automated business insights, a 2×2 dashboard, and model persistence** into a single end-to-end workflow.

- **8 Engineered Features:**
  1. `content_age` (`2026 - release_year`)
  2. `title_length` (`title.str.len()`)
  3. `director_count` (comma-separated count)
  4. `genre_count` (comma-separated `listed_in` count)
  5. `country_count` (comma-separated `country` count)
  6. `duration_value` (regex-extracted integer from `duration`)
  7. `added_year` (parsed from `date_added`)
  8. `added_month` (parsed from `date_added`)
- **Supervised Pipeline (`ColumnTransformer` + `Pipeline`):**
  - Predicts 14-class `rating` using 10 features (`type`, `release_year`, `content_age`, `title_length`, `director_count`, `genre_count`, `country_count`, `duration_value`, `country`, `listed_in`) with `class_weight="balanced"` on a stratified 80/20 split (`7,032` train / `1,758` test).
  - **Random Forest** (`n_estimators=100`, `class_weight='balanced'`, `n_jobs=-1`): **`52.50%`** accuracy (`Weighted F1 = 0.51`, `Macro F1 = 0.33`) — selected as `best_model`.
  - **Decision Tree** (`class_weight='balanced'`): **`42.26%`** accuracy (`Weighted F1 = 0.42`, `Macro F1 = 0.28`).
  - **Logistic Regression** (`max_iter=1000`, `class_weight='balanced'`): **`27.70%`** accuracy (`Weighted F1 = 0.32`, `Macro F1 = 0.19`).
- **Unsupervised Clustering:** Standardizes the 7 numeric features (`StandardScaler`) and fits `KMeans(n_clusters=4, random_state=42, n_init=10)` into `content_cluster`.
- **Visual Suite (8 Plots):** Movies vs. TV Shows countplot, Release Trends (`1925–2021`), Top 10 Genres, Top 10 Countries, Model Performance Comparison, 14×14 Random Forest Confusion Matrix, Content Segmentation Scatter (`release_year` vs. `duration_value`), and the unified 2×2 `Netflix_Final_Dashboard.png`.
- **Exported Production Artifacts:** `Netflix_Best_Model.pkl`, `Netflix_Clustering_Model.pkl`, `Netflix_Scaler.pkl`, `Netflix_Cleaned_Dataset.csv`, `Netflix_Model_Results.csv`, and `Netflix_Final_Dashboard.png`.

---

## 📈 Model Performance Summary

| Task | Model / Algorithm | Target / Task | Evaluation Strategy | Verified Metric(s) |
| :---: | :--- | :--- | :--- | :--- |
| **1** | `TfidfVectorizer` + `cosine_similarity` | Top-5 Content Recommendations | Query test (`"Ganglands"`) | Avg `0.703` · Max `0.856` · Min `0.580` |
| **2** | **`LogisticRegression(max_iter=3000)`** | `type` (Movie vs. TV Show) | Stratified 80/20 Holdout | **Accuracy: `99.37%`** |
| **2** | `DecisionTreeClassifier` | `type` (Movie vs. TV Show) | Stratified 80/20 Holdout | Accuracy: `98.81%` |
| **2** | `RandomForestClassifier` | `type` (Movie vs. TV Show) | Stratified 80/20 Holdout | Accuracy: `96.93%` (Weighted F1: `0.97`) |
| **3** | **`RandomForestClassifier(n_estimators=100)`** | `rating` (14 classes) | 80/20 Holdout | **Accuracy: `52.33%`** |
| **3** | `DecisionTreeClassifier(criterion='gini')` | `rating` (14 classes) | 80/20 Holdout | Accuracy: `46.87%` |
| **4** | `KMeans(n_clusters=4)` + `PCA(2)` | Catalog Segmentation | Elbow Curve (`k = 1..10`) | 4 Clusters (`487` / `2,649` / `2,906` / `2,748`) |
| **5** | `LinearRegression` | Annual `date_added` Count | Full Data (`n=14`) / 80-20 Split | In-sample R²: `0.7528` (MAE `346.07`) · Split R²: `0.5358` |
| **5** | `RandomForestRegressor(n_estimators=100)` | Annual `date_added` Count | Full Data (`n=14`) / 80-20 Split | In-sample R²: `0.9909` (MAE `43.74`) · Split R²: **`0.7710`** |
| **6** | **`RandomForestClassifier(class_weight='balanced')`** | `rating` (14 classes, engineered) | Stratified 80/20 Holdout | **Accuracy: `52.50%`** (Weighted F1: `0.51`) |
| **6** | `DecisionTreeClassifier(class_weight='balanced')` | `rating` (14 classes, engineered) | Stratified 80/20 Holdout | Accuracy: `42.26%` (Weighted F1: `0.42`) |
| **6** | `LogisticRegression(max_iter=1000, balanced)` | `rating` (14 classes, engineered) | Stratified 80/20 Holdout | Accuracy: `27.70%` (Weighted F1: `0.32`) |

---

## 🛠️ Tech Stack & Environment

Tested and executed with **Python 3.13.5** (`ipykernel`) and the following core packages:

- **Data Manipulation:** `pandas` (`2.3.3`), `numpy` (`2.3.5`)
- **Machine Learning & NLP:** `scikit-learn` (`1.8.0`) — `TfidfVectorizer`, `cosine_similarity`, `ColumnTransformer`, `Pipeline`, `OneHotEncoder`, `SimpleImputer`, `StandardScaler`, `LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier`, `RandomForestRegressor`, `LinearRegression`, `KMeans`, `PCA`
- **Data Visualization:** `matplotlib` (`3.10.7`), `seaborn` (`0.12.2`)
- **Model Persistence:** `joblib` (`1.5.2`)

---

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/bhumivirani070625-ux/Auspify-ML-Internship.git
cd Auspify-ML-Internship
```

### 2. Set Up the Python Environment
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
# source .venv/bin/activate

pip install pandas numpy matplotlib seaborn scikit-learn joblib jupyter
```

### 3. Launch & Run Notebooks
```bash
jupyter notebook
```
Make sure `Dataset.csv` stays in the same working directory as the `.ipynb` files so `pd.read_csv("Dataset.csv")` resolves without path changes. You can run the notebooks in any order (`Task 1` → `Task 6`).

### 4. Example: Reusing Exported Artifacts from Task 6
After running `Task_6_Netflix Content Success Analytics Engine.ipynb`, you can load the saved classifier directly in Python:
```python
import joblib
import pandas as pd

model = joblib.load("Netflix_Best_Model.pkl")
sample = pd.DataFrame([{
    "type": "Movie",
    "release_year": 2021,
    "content_age": 5,
    "title_length": 15,
    "director_count": 1,
    "genre_count": 2,
    "country_count": 1,
    "duration_value": 105,
    "country": "United States",
    "listed_in": "Dramas, International Movies"
}])

print("Predicted Rating:", model.predict(sample)[0])
```

---

## 💡 Technical Observations & Engineering Notes

Reviewing all six notebooks together highlights several transparent methodological insights worth keeping in mind:

1. **Multi-Class Rating Complexity (Tasks 3 & 6):** Predicting 14 granular maturity ratings without plot descriptions (`description`) or cast lists (`cast`) caps accuracy around ~52.5%, especially because minority ratings (`NC-17`: 3, `UR`: 3, `TV-Y7-FV`: 6) lack sufficient samples while `TV-MA` and `TV-14` frequently overlap in genre/country metadata.
2. **Mixed Duration Units in Clustering (Tasks 4 & 6):** Extracting a single numeric token from `duration` mixes Movie minutes (`~90–125`) with TV Show seasons (`~1–17`), which naturally separates TV Shows from Movies along that axis in `KMeans`.
3. **Forecasting Sample Scope (Task 5):** Annual `date_added` aggregation spans 14 points (`2008–2021`, with 2021 ending in September). Tree-based regressors (`RandomForestRegressor`) fit historical curvature closely (`R² = 0.77` on split) but cannot extrapolate beyond historical training values, whereas `LinearRegression` extrapolates upward without reflecting the 2020–2021 inflection.
4. **Placeholder Values:** `Dataset.csv` uses `"Not Given"` (e.g., `287` times in `country`) instead of `NaN`, meaning `isnull().sum()` reports `0` nulls while `"Not Given"` still surfaces in top-country EDA rankings.
5. **Task 2 Notebook Variable Reuse:** In Task 2, `LogisticRegression` (`99.37%`) runs first and then `model`/`y_pred` are reassigned in the Decision Tree / Random Forest loop, so the displayed classification report and confusion matrix correspond to `RandomForestClassifier` (`96.93%`).

---

## 🔮 Future Enhancements

- [ ] **Interactive Web UI (Streamlit / Gradio):** Build a unified dashboard integrating Task 1's `recommend()` search bar, Task 2/6 prediction forms using `Netflix_Best_Model.pkl`, and interactive Task 4/5 charts.
- [ ] **Multi-Hot Genre & Country Encoding:** Replace raw comma-joined `listed_in` and `country` strings with `MultiLabelBinarizer` or TF-IDF features to boost Task 3/6 rating accuracy.
- [ ] **Group/Coarse Rating Mapping:** Consolidate the 14 fine-grained ratings into broader audience tiers (e.g., *Kids*, *Teens*, *Adults*) to address class imbalance.
- [ ] **Chronological Time-Series Validation:** Evaluate Task 5 using walk-forward / chronological train-test splits and monthly granularity (`Prophet` / `SARIMAX`).
- [ ] **Filename & Code Cleanup:** Standardize notebook filenames (removing spaces and Task 1's double `.ipynb.ipynb` extension) and add `StandardScaler` to Task 6's `ColumnTransformer` so `LogisticRegression` converges cleanly.

---

## 👩‍💻 Author & Acknowledgments

- **Author:** **Bhumi Virani**
  - GitHub: [@bhumivirani070625-ux](https://github.com/bhumivirani070625-ux)
  - Focus: Aspiring Data Scientist | Python | Machine Learning | Data Analytics
- **Internship Program:** **Auspify Technologies** — 4-Week Machine Learning Internship Program
  - Website: [www.auspify.com](https://www.auspify.com)
  - LinkedIn: `@auspify-technologies` · Contact: `support@auspify.com`
