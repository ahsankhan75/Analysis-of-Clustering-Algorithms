# Comparative Analysis of Clustering Algorithms

A hands-on machine learning project that explores, compares, and applies multiple clustering algorithms across synthetic, numerical, and categorical datasets. The work progresses from visual intuition on toy data, through rigorous cluster-count selection on customer segmentation data, to real-world credit card analysis with outlier detection, and finally to categorical clustering with K-Modes.

This repository contains a single end-to-end Jupyter notebook that was originally developed as a structured assignment on Kaggle. It demonstrates not only *how* to run clustering algorithms, but *why* different algorithms succeed or fail depending on data geometry, dimensionality, noise, and feature type.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Key Results at a Glance](#key-results-at-a-glance)
- [Theoretical Background](#theoretical-background)
  - [What Is Clustering?](#what-is-clustering)
  - [K-Means Clustering](#k-means-clustering)
  - [DBSCAN](#dbscan)
  - [K-Modes Clustering](#k-modes-clustering)
  - [Choosing the Number of Clusters](#choosing-the-number-of-clusters)
  - [Dimensionality Reduction with PCA](#dimensionality-reduction-with-pca)
- [How Theory Was Applied in This Project](#how-theory-was-applied-in-this-project)
  - [Part 1: Visual Intuition on Synthetic Data](#part-1-visual-intuition-on-synthetic-data)
  - [Part 2: Optimal Cluster Count — Mall Customers](#part-2-optimal-cluster-count--mall-customers)
  - [Part 3: Real-World Credit Card Data](#part-3-real-world-credit-card-data)
  - [Part 4: K-Modes on Categorical Car Data](#part-4-k-modes-on-categorical-car-data)
- [Project Structure & Navigation Guide](#project-structure--navigation-guide)
  - [Repository Layout](#repository-layout)
  - [Notebook Cell Map](#notebook-cell-map)
  - [How to Read the Notebook as a Visitor](#how-to-read-the-notebook-as-a-visitor)
- [Datasets Used](#datasets-used)
- [Setup & Running Locally](#setup--running-locally)
- [Dependencies](#dependencies)
- [Key Insights & Conclusions](#key-insights--conclusions)
- [Limitations & Future Work](#limitations--future-work)
- [References](#references)
- [License](#license)

---

## Project Overview

### What This Project Does

This project conducts a **comparative analysis of clustering algorithms** by answering four progressively harder questions:

| Phase | Question | Algorithm(s) | Dataset Type |
|-------|----------|--------------|--------------|
| **Part 1** | How do algorithms behave on ideal vs. non-linear geometry? | K-Means, DBSCAN | Synthetic (blobs, moons) |
| **Part 2** | How many clusters should we use? | K-Means + Elbow + Silhouette | Numerical (2D customer features) |
| **Part 3** | How do we segment real noisy data and find outliers? | K-Means, DBSCAN, PCA | High-dimensional numerical |
| **Part 4** | How do we cluster categorical data? | K-Modes | Purely categorical |

### Learning Objectives Achieved

- Understand the **strengths and weaknesses** of partition-based (K-Means), density-based (DBSCAN), and mode-based (K-Modes) clustering
- Learn how to **evaluate clustering quality** using inertia, silhouette score, and cost functions
- Apply clustering to **real-world noisy data** with missing values and high dimensionality
- Recognize that **no single algorithm is universal** — algorithm choice must match data type and business goal

### Tools & Libraries

- **Python 3**
- **scikit-learn** — K-Means, DBSCAN, PCA, StandardScaler, synthetic data generators, silhouette score
- **pandas** — data loading, cleaning, and cluster assignment
- **NumPy** — numerical operations
- **Matplotlib** — all visualizations
- **kmodes** — K-Modes clustering for categorical data

---

## Key Results at a Glance

| Experiment | Best Configuration | Key Finding |
|------------|-------------------|-------------|
| K-Means on blobs | `k=3` | Works well on spherical, well-separated clusters |
| K-Means on moons | `k=2` | **Fails** — cannot capture crescent-shaped, non-linear structure |
| DBSCAN on moons | `eps=0.3`, `min_samples=5` | Succeeds where K-Means fails by following density |
| Mall Customers optimal K | **k = 5** (Silhouette = **0.554**) | Five distinct income/spending segments |
| Credit Card segmentation | **k = 2** (K-Means on scaled data) | Two broad customer groups for investigator assignment |
| Credit Card outlier detection | DBSCAN `eps=2000`, `min_samples=6` | **814 individuals** flagged as density outliers |
| Car Evaluation (K-Modes) | **k = 2** (cost elbow) | Two categorical car profile groups |

---

## Theoretical Background

### What Is Clustering?

**Clustering** is an unsupervised learning technique that groups data points so that members of the same group (cluster) are more similar to each other than to members of other groups. Unlike classification, there are no predefined labels — the algorithm discovers structure in the data on its own.

The central challenge in clustering is that "similarity" depends on:
- **Distance metric** (Euclidean, Manhattan, matching dissimilarity)
- **Data geometry** (spherical blobs vs. curved manifolds)
- **Feature type** (numerical vs. categorical)
- **Noise and outliers** present in real data

---

### K-Means Clustering

**K-Means** is a *partition-based* clustering algorithm that divides data into exactly `k` clusters.

#### How It Works

1. Initialize `k` cluster centroids (typically randomly)
2. **Assign** each point to the nearest centroid (by Euclidean distance)
3. **Update** each centroid to the mean of all points assigned to it
4. Repeat steps 2–3 until convergence (assignments stop changing)

#### Mathematical Intuition

K-Means minimizes **inertia** (also called within-cluster sum of squares, WCSS):

$$\text{Inertia} = \sum_{i=1}^{k} \sum_{x \in C_i} \|x - \mu_i\|^2$$

where $\mu_i$ is the centroid of cluster $C_i$.

#### Strengths
- Fast and scalable
- Works well on **spherical, equally-sized** clusters
- Simple to implement and interpret

#### Weaknesses
- Must specify `k` in advance
- Assumes clusters are **convex and isotropic** (roughly circular)
- Sensitive to initialization and outliers
- **Cannot handle non-linear cluster shapes** (e.g., crescents, rings)

---

### DBSCAN

**DBSCAN** (Density-Based Spatial Clustering of Applications with Noise) is a *density-based* algorithm that finds clusters as dense regions separated by sparse regions.

#### How It Works

Given two parameters:
- **`eps`** — maximum distance between two points to be considered neighbors
- **`min_samples`** — minimum number of points in a neighborhood to form a dense core

Points are classified as:
- **Core points** — have at least `min_samples` neighbors within `eps`
- **Border points** — within `eps` of a core point but not core themselves
- **Noise points** — labeled as `-1` (outliers)

#### Strengths
- Discovers clusters of **arbitrary shape** (moons, spirals, etc.)
- Does **not require specifying k** in advance
- Explicitly identifies **outliers/noise**

#### Weaknesses
- Sensitive to `eps` and `min_samples` tuning
- Struggles with clusters of **varying density**
- Performance degrades in **high dimensions** (curse of dimensionality)

---

### K-Modes Clustering

**K-Modes** extends the K-Means concept to **categorical data**, where traditional means and Euclidean distances are meaningless.

#### How It Works

1. Initialize `k` cluster modes (most frequent category per attribute)
2. Assign each point to the cluster whose **mode** is closest
3. Update modes to the most frequent category in each attribute column
4. Repeat until convergence

#### Key Differences from K-Means

| Concept | K-Means | K-Modes |
|---------|---------|---------|
| Cluster center | Mean (numerical average) | Mode (most frequent category) |
| Distance metric | Euclidean distance | Matching dissimilarity |
| Cost function | Inertia (sum of squared distances) | Cost (total mismatches) |
| Data type | Numerical | Categorical |

#### Matching Dissimilarity

Distance between two categorical records is the **count of attributes that differ**:

$$d(x, y) = \sum_{j=1}^{m} \mathbb{1}(x_j \neq y_j)$$

If two cars share the same value for "safety" but differ on "doors", that contributes 1 to the distance.

---

### Choosing the Number of Clusters

Selecting the right `k` is one of the hardest problems in clustering. This project uses two complementary methods:

#### 1. Elbow Method (Inertia / Cost)

Plot inertia (K-Means) or cost (K-Modes) against `k`. Look for the **"elbow"** — the point where adding more clusters yields diminishing returns.

**Why inertia is necessary:** Inertia measures cluster tightness (sum of squared distances to centroids). As `k` increases, inertia always decreases. The elbow point balances underfitting (too few clusters) and overfitting (too many clusters).

**Empirical upper bound used in this project:**

$$\text{max\_k} = \left\lfloor \sqrt{\frac{n}{2}} \right\rfloor$$

where `n` is the number of samples. This prevents testing unreasonably large values of `k`.

**Why plotting is mandatory for the Elbow Method:** There is no single "best" inertia value — it always decreases. You must **visually identify the inflection point** where the curve bends.

#### 2. Silhouette Score

For each point $i$, the silhouette score measures how similar it is to its own cluster vs. the nearest other cluster:

$$s(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))}$$

where:
- $a(i)$ = mean distance to other points in the same cluster
- $b(i)$ = mean distance to points in the nearest other cluster

**Range:** $[-1, 1]$
- **+1** → well-clustered
- **0** → on the boundary between clusters
- **-1** → likely misassigned

**Why Silhouette is a "straight answer":** Unlike inertia, a higher silhouette score directly means better-defined clusters. You can simply pick the `k` with the highest score.

| Method | Requires Plot? | Selection Criterion |
|--------|---------------|---------------------|
| Elbow (Inertia) | Yes — visual inflection | Rate of decrease levels off |
| Silhouette Score | Optional — numerical max | Highest score wins |

---

### Dimensionality Reduction with PCA

**Principal Component Analysis (PCA)** projects high-dimensional data onto fewer dimensions while preserving maximum variance. This project uses PCA to **visualize** 17-dimensional credit card data in 2D scatter plots.

PCA is used here for **visualization only**, not as a preprocessing step before clustering (except where noted). Clustering was performed in the original feature space (scaled), and PCA was applied afterward to make results interpretable.

---

## How Theory Was Applied in This Project

### Part 1: Visual Intuition on Synthetic Data

**Goal:** Build geometric intuition for when each algorithm succeeds or fails.

#### Datasets Generated

```python
X_blobs, _ = make_blobs(n_samples=300, centers=3, random_state=42)
X_moons, _ = make_moons(n_samples=300, noise=0.05, random_state=42)
```

| Dataset | Shape | Clusters | Purpose |
|---------|-------|----------|---------|
| **Blobs** | 3 spherical Gaussian clusters | 3 | Ideal case for K-Means |
| **Moons** | 2 interleaving crescents | 2 | Non-linear case that breaks K-Means |

#### Algorithms Applied

**K-Means:**
```python
kmeans_blobs = KMeans(n_clusters=3, random_state=42)
kmeans_moons = KMeans(n_clusters=2, random_state=42)
```

**DBSCAN:**
```python
dbscan_blobs = DBSCAN(eps=0.5, min_samples=5)
dbscan_moons = DBSCAN(eps=0.3, min_samples=5)
```

#### Key Observation

> **Why does K-Means fail on moons?**

K-Means is designed to find round, circular blobs. It separates groups by drawing straight lines (Voronoi boundaries) between centroid points. The moons dataset consists of two curved, interlocking crescents — a straight partition always cuts through one moon incorrectly.

**K-Means thinks in circles; the data is shaped like crescents.**

DBSCAN, by contrast, follows density along the curved manifolds and correctly identifies both moon-shaped clusters.

#### Where to Find This in the Notebook

| Content | Cell Index |
|---------|-----------|
| Part 1 introduction & theory answer | Cell 1 |
| Imports | Cell 2 |
| Data generation (blobs + moons) | Cell 3 |
| `plot_clusters()` helper function | Cell 4 |
| K-Means implementation | Cell 5 |
| K-Means visualizations | Cell 6 |
| DBSCAN implementation | Cell 7 |
| DBSCAN visualization (blobs) | Cell 8 |

---

### Part 2: Optimal Cluster Count — Mall Customers

**Goal:** Determine the optimal number of customer segments using the Elbow Method and Silhouette Score.

#### Dataset

**Mall Customer Segmentation Data** — 200 customers with features including Age, Gender, Annual Income, and Spending Score.

#### Features Used

Only two numerical features were selected for clustering (enabling 2D visualization and clean interpretation):

```python
X = df[['Annual Income (k$)', 'Spending Score (1-100)']].values
```

#### Methodology

1. **Compute max_k** using the empirical rule: `max_k = int(sqrt(n_samples / 2))`
2. **Elbow Method:** Fit K-Means for `k = 1` to `max_k`, record inertia, plot the curve
3. **Silhouette Score:** Fit K-Means for `k = 2` to `max_k`, compute silhouette for each

#### Results

| k | Silhouette Score |
|---|-----------------|
| 2 | 0.396 |
| 3 | 0.468 |
| 4 | 0.494 |
| **5** | **0.554** ← Best |
| 6 | 0.513 |
| 7 | 0.502 |
| 8 | 0.496 |
| 9 | 0.456 |
| 10 | 0.443 |

**Optimal k = 5** — the highest silhouette score indicates customers are most compact within their segments and well-separated from other segments. This aligns with the classic mall customer segmentation story: five distinct groups based on income and spending behavior (e.g., high income/high spenders, low income/low spenders, etc.).

#### Where to Find This in the Notebook

| Content | Cell Index |
|---------|-----------|
| Part 2 introduction | Cell 9 |
| Imports (pandas, silhouette) | Cell 10 |
| Load Mall Customers CSV | Cell 11 |
| Feature extraction | Cell 12 |
| Elbow Method explanation | Cells 13–14 |
| Elbow Method implementation & plot | Cell 15 |
| Silhouette instructions | Cell 16 |
| Silhouette implementation, plot & scores | Cell 17 |
| Best k analysis | Cells 18–19 |

---

### Part 3: Real-World Credit Card Data

**Goal:** Apply clustering to noisy, high-dimensional real-world data for two distinct government investigation scenarios.

#### Dataset

**Credit Card Dataset for Clustering (CC GENERAL)** — ~8,950 credit card customers with 17 numerical features including balance, purchases, cash advances, frequency, and transaction counts.

#### Data Preprocessing Pipeline

```python
# 1. Remove rows with missing critical columns
df.dropna(subset=['PURCHASES', 'CASH_ADVANCE_FREQUENCY'], inplace=True)

# 2. Prepare feature matrix (drop ID, impute remaining NaN with column means)
X_credit = df.drop('CUST_ID', axis=1)
X_credit = X_credit.fillna(X_credit.mean())

# 3. Standardize features for K-Means (distance-based algorithm)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_credit)
```

**Why standardization matters:** K-Means uses Euclidean distance. Features like `BALANCE` (range: thousands) would dominate over features like `FREQUENCY` (range: 0–1) without scaling.

---

#### Scenario 1: Strategic Segmentation (K-Means)

**Business Context:** The government has limited investigators and needs to assign each investigator to a homogeneous group of similar individuals.

**Approach:**
1. Test K-Means for `k = 2` to `10` on scaled data
2. Select `k` with highest silhouette score → **k = 2**
3. Assign cluster labels to the dataframe
4. Visualize with PCA

```python
kmeans_final = KMeans(n_clusters=optimal_k, random_state=42)
df['Cluster'] = kmeans_final.fit_predict(X_scaled)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
# Scatter plot colored by cluster
```

**Result:** Two distinct customer segments identified — `[0, 1]` — enabling efficient investigator assignment.

---

#### Scenario 2: Outlier Detection (DBSCAN)

**Business Context:** New intelligence requires identifying individuals who share no similarity with at least 5 immediate neighbors within a specific distance. These are candidates for deeper investigation.

**Parameters:** `min_samples = 6` (at least 5 neighbors + the point itself), `eps = 2000`

**Approach:**
```python
dbscan = DBSCAN(eps=2000, min_samples=6)
clusters = dbscan.fit_predict(X_credit)  # on raw (unscaled) features

investigation_targets = df[clusters == -1]
total_investigated = len(investigation_targets)  # → 814 individuals
```

**Why DBSCAN for this scenario?** Unlike K-Means, DBSCAN explicitly labels points that don't belong to any dense region as **noise (-1)**. This directly answers the business question: "Who has no similar neighbors?"

**Visualizations produced:**
1. Raw feature scatter (Balance vs. Purchases) colored by DBSCAN labels
2. PCA 2D projection showing outlier points in purple

---

#### Where to Find This in the Notebook

| Content | Cell Index |
|---------|-----------|
| Part 3 introduction | Cell 20 |
| Load credit card dataset | Cell 22 |
| Drop missing rows | Cell 23 |
| Inspect last 19 rows | Cell 24 |
| Feature matrix + imputation | Cell 25 |
| StandardScaler | Cell 26 |
| Scenario 1 description | Cell 27 |
| Silhouette-based optimal k selection | Cell 28 |
| Final K-Means clustering | Cell 29 |
| Verify unique clusters | Cell 30 |
| PCA visualization instructions | Cell 31 |
| PCA scatter plot (Scenario 1) | Cell 32 |
| Scenario 2 description | Cell 33 |
| DBSCAN outlier detection | Cell 34 |
| PCA visualization (Scenario 2) | Cell 35–36 |
| Print total investigated count | Cell 37 |

---

### Part 4: K-Modes on Categorical Car Data

**Goal:** Demonstrate that clustering algorithms must be adapted to data type — K-Means cannot be applied to categorical features.

#### Dataset

**Car Evaluation Data Set** — 1,728 car instances described by 6 categorical attributes:

| Column | Values |
|--------|--------|
| `buying` | vhigh, high, med, low |
| `maint` | vhigh, high, med, low |
| `doors` | 2, 3, 4, 5more |
| `persons` | 2, 4, more |
| `lug_boot` | small, med, big |
| `safety` | low, med, high |
| `class` | unacc, acc, good, vg *(target — dropped for clustering)* |

#### Methodology

```python
X_categorical = df.drop('class', axis=1)

# Elbow method using K-Modes cost (not inertia)
for k in range(1, 11):
    kmodes = KModes(n_clusters=k, init='Huang', n_init=5, verbose=0)
    kmodes.fit(X_categorical)
    costs.append(kmodes.cost_)

# Optimal k = 2 (elbow in cost curve)
km_final = KModes(n_clusters=2, init='Huang', n_init=5, verbose=0)
df['Cluster'] = km_final.fit_predict(X_categorical)
```

#### Conceptual Answers

1. **Why can't K-Means be applied directly?**
   K-Means computes numerical means. You cannot average categorical values like "vhigh" and "low" — the concept of a centroid is undefined for categorical data.

2. **What does "mode" represent in K-Modes?**
   The most frequent category for each attribute within a cluster — the "typical example" of that group.

3. **How is distance calculated?**
   **Matching dissimilarity** — count the number of attributes where two records differ. Same category = 0 contribution; different category = 1.

#### Where to Find This in the Notebook

| Content | Cell Index |
|---------|-----------|
| K-Modes theory introduction | Cell 38 |
| Dataset name | Cell 39 |
| Instructions | Cell 40 |
| Install `kmodes` package | Cell 41 |
| Load & label car dataset | Cell 42 |
| Cost elbow method & plot | Cell 43 |
| Final K-Modes clustering (k=2) | Cell 44 |
| Conceptual questions | Cell 45 |
| Written answers | Cell 46 |

---

## Project Structure & Navigation Guide

### Repository Layout

```
Analysis of Clustering Algorithms/
│
├── README.md                                          ← You are here
├── requirements.txt                                   ← Python dependencies
├── .gitignore                                         ← Git ignore rules
│
└── Comparative_Analysis_Clustering_Algorithms.ipynb   ← Main project notebook (47 cells)
```

This is intentionally a **minimal, notebook-centric repository**. All analysis, theory explanations, visualizations, and results live in a single Jupyter notebook. There are no separate scripts, modules, or configuration files — the notebook *is* the project.

---

### Notebook Cell Map

Use this map to jump directly to any section when browsing the notebook:

```
Cell  0  │ Assignment title, objectives, tools, dataset instructions
         │
Cell  1  │ ★ PART 1: Visual Intuition (intro + K-Means on moons explanation)
Cell  2  │     Imports: numpy, matplotlib, sklearn
Cell  3  │     Generate blobs & moons datasets
Cell  4  │     plot_clusters() helper function
Cell  5  │     K-Means: fit on blobs (k=3) and moons (k=2)
Cell  6  │     K-Means: scatter plot visualizations
Cell  7  │     DBSCAN: fit on blobs and moons
Cell  8  │     DBSCAN: scatter plot visualization (blobs)
         │
Cell  9  │ ★ PART 2: Finding Optimal K (intro)
Cell 10  │     Imports: pandas, silhouette_score
Cell 11  │     Load Mall Customers dataset
Cell 12  │     Extract Income & Spending Score features
Cell 13  │     Elbow Method instructions
Cell 14  │     Why inertia is necessary (written answer)
Cell 15  │     Elbow Method: implementation + plot
Cell 16  │     Silhouette Score instructions
Cell 17  │     Silhouette: implementation + plot + printed scores
Cell 18  │     Best k answer (k=5, score=0.554)
Cell 19  │     Elbow vs Silhouette comparison (written answer)
         │
Cell 20  │ ★ PART 3: Real-World Data (intro)
Cell 22  │     Load Credit Card dataset
Cell 23  │     Drop rows with missing PURCHASES / CASH_ADVANCE_FREQUENCY
Cell 24  │     Inspect last 19 rows
Cell 25  │     Build feature matrix, impute NaN with means
Cell 26  │     StandardScaler on features
Cell 27  │     Scenario 1: Government segmentation brief
Cell 28  │     Silhouette sweep (k=2..10) → optimal_k
Cell 29  │     K-Means final clustering, assign df['Cluster']
Cell 30  │     Print unique cluster labels
Cell 31  │     PCA visualization instructions
Cell 32  │     PCA scatter plot (Scenario 1)
Cell 33  │     Scenario 2: Outlier detection brief
Cell 34  │     DBSCAN outlier detection + raw feature plot
Cell 35  │     PCA visualization note
Cell 36  │     PCA scatter plot (Scenario 2, outliers in purple)
Cell 37  │     Print total individuals flagged: 814
         │
Cell 38  │ ★ PART 4: K-Modes Clustering (theory)
Cell 39  │     Dataset: Car Evaluation
Cell 40  │     K-Modes instructions
Cell 41  │     pip install kmodes
Cell 42  │     Load car dataset, assign column names
Cell 43  │     Cost elbow method + plot
Cell 44  │     Final K-Modes (k=2), assign clusters
Cell 45  │     Conceptual questions
Cell 46  │     Written answers
```

---

### How to Read the Notebook as a Visitor

If you are exploring this repository for the first time, follow this reading order:

#### Quick Tour (~10 minutes)
1. Open `Comparative_Analysis_Clustering_Algorithms.ipynb`
2. Read the **markdown cells only** (they contain all theory, context, and written answers)
3. Skim the **output plots** under code cells to see visual results

#### Deep Dive (~30–45 minutes)
1. **Start at Cell 0** for project context
2. **Part 1 (Cells 1–8):** Run or review synthetic data experiments — this is the foundation for understanding algorithm behavior
3. **Part 2 (Cells 9–19):** Study the Elbow and Silhouette methodology — note the empirical `max_k` formula and the k=5 result
4. **Part 3 (Cells 20–37):** Follow the full real-world pipeline: load → clean → scale → cluster → visualize. Pay attention to how the *same dataset* is used differently for segmentation (K-Means) vs. outlier detection (DBSCAN)
5. **Part 4 (Cells 38–46):** See how categorical data requires a fundamentally different algorithm

#### What to Look For in Code Cells
- **TODO comments** mark the original assignment tasks that were implemented
- **Cells marked "DON'T CHANGE THIS CODE"** contain provided helper code (data generation, plotting)
- **Markdown cells with bold questions** contain the analytical write-ups — these are as important as the code

#### What to Look For in Outputs
- **Scatter plots** in Part 1 show the K-Means vs. DBSCAN comparison on blobs and moons
- **Elbow and Silhouette plots** in Part 2 show the cluster count selection process
- **PCA projections** in Part 3 reduce 17 dimensions to 2 for visual interpretation
- **Cost curve** in Part 4 shows the K-Modes elbow

---

## Datasets Used

| Dataset | Source | Features | Records | Used In |
|---------|--------|----------|---------|---------|
| **Synthetic Blobs** | `sklearn.datasets.make_blobs` | 2D coordinates | 300 | Part 1 |
| **Synthetic Moons** | `sklearn.datasets.make_moons` | 2D coordinates | 300 | Part 1 |
| **Mall Customers** | [Kaggle: Customer Segmentation](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python) | 5 columns (2 used) | 200 | Part 2 |
| **Credit Card (CC GENERAL)** | [Kaggle: CC Data](https://www.kaggle.com/datasets/arjunbhasin2013/ccdata) | 18 columns (17 used) | ~8,950 | Part 3 |
| **Car Evaluation** | [Kaggle: Car Evaluation](https://www.kaggle.com/datasets/elikplim/car-evaluation-data-set) | 7 categorical columns | 1,728 | Part 4 |

> **Note:** The notebook was originally written for **Kaggle** and uses Kaggle input paths (e.g., `/kaggle/input/datasets/...`). For local execution, download the three external datasets and update the `pd.read_csv()` paths accordingly. See [Setup & Running Locally](#setup--running-locally).

---

## Setup & Running Locally

### Prerequisites

- Python 3.8+
- pip

### Installation

```bash
# Clone the repository
git clone https://github.com/<your-username>/Analysis-of-Clustering-Algorithms.git
cd "Analysis of Clustering Algorithms"

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # macOS/Linux
# venv\Scripts\activate         # Windows

# Install dependencies
pip install -r requirements.txt
```

### Download Datasets

Download the three external datasets from Kaggle (free account required):

1. **Mall Customers** → save as `data/Mall_Customers.csv`
2. **CC GENERAL** → save as `data/CC GENERAL.csv`
3. **Car Evaluation** → save as `data/car_evaluation.csv`

Then update the three `pd.read_csv()` paths in the notebook:

```python
# Part 2 — Cell 11
df = pd.read_csv('data/Mall_Customers.csv')

# Part 3 — Cell 22
df = pd.read_csv('data/CC GENERAL.csv')

# Part 4 — Cell 42
df = pd.read_csv('data/car_evaluation.csv', header=None)
```

> Parts 1 (blobs/moons) require no external data — they are generated in-memory by scikit-learn.

### Run the Notebook

```bash
jupyter notebook Comparative_Analysis_Clustering_Algorithms.ipynb
```

Or with JupyterLab:

```bash
jupyter lab Comparative_Analysis_Clustering_Algorithms.ipynb
```

Run cells sequentially from top to bottom. Each part builds on the previous one conceptually, though Parts 3 and 4 are independent of each other.

---

## Dependencies

All dependencies are listed in `requirements.txt`:

| Package | Purpose |
|---------|---------|
| `numpy` | Numerical operations |
| `pandas` | Data loading and manipulation |
| `matplotlib` | Plotting and visualization |
| `scikit-learn` | K-Means, DBSCAN, PCA, StandardScaler, metrics, synthetic data |
| `kmodes` | K-Modes clustering for categorical data |
| `jupyter` | Notebook runtime |

---

## Key Insights & Conclusions

### 1. Algorithm Selection Must Match Data Geometry
K-Means excels on spherical blobs but fails on crescent-shaped moons. DBSCAN handles arbitrary shapes by following density. **Always visualize your data before choosing an algorithm.**

### 2. No Universal "Best" Cluster Count Method
The Elbow Method and Silhouette Score can disagree. In Part 2, the elbow suggested a different k than the silhouette maximum (k=5). Use multiple methods and domain knowledge together.

### 3. Preprocessing Is Critical for Real Data
The credit card dataset required missing value removal, mean imputation, and standardization. Skipping any of these steps would produce misleading clusters.

### 4. The Same Algorithm Can Serve Different Goals
In Part 3, K-Means was used for **segmentation** (grouping similar customers) while DBSCAN was used for **outlier detection** (finding individuals with no dense neighbors). The algorithm choice followed the business question, not just the data.

### 5. Categorical Data Requires Different Tools
K-Means fundamentally cannot cluster categorical features. K-Modes adapts the paradigm with modes instead of means and matching dissimilarity instead of Euclidean distance.

### 6. Visualization Bridges the Interpretability Gap
PCA was essential for understanding 17-dimensional clustering results. Without dimensionality reduction, the clusters would be invisible to human interpretation.

---

## Limitations & Future Work

| Limitation | Potential Improvement |
|------------|----------------------|
| DBSCAN parameters (`eps`, `min_samples`) were set manually | Implement `k-distance graph` for automatic `eps` selection |
| Only silhouette score used for optimal k in Part 3 | Compare with Gap Statistic or Calinski-Harabasz Index |
| K-Means on moons plot shown but DBSCAN moons plot not included | Add DBSCAN moons visualization for complete comparison |
| Kaggle-specific file paths | Add a `data/` directory with configurable paths via environment variables |
| Single random seed (`random_state=42`) | Run multiple seeds and report stability |
| No ground-truth evaluation on real datasets | Use the car evaluation `class` column for external validation of K-Modes clusters |
| Notebook-only structure | Refactor into reusable Python modules for production use |

---

## References

- Arthur, D., & Vassilvitskii, S. (2007). *k-means++: The advantages of careful seeding.* SODA.
- Ester, M., et al. (1996). *A density-based algorithm for discovering clusters in large spatial databases with noise.* KDD.
- Huang, Z. (1998). *Extensions to the k-means algorithm for clustering large data sets with categorical values.* Data Mining and Knowledge Discovery.
- Rousseeuw, P. J. (1987). *Silhouettes: A graphical aid to the interpretation and validation of cluster analysis.* Journal of Computational and Applied Mathematics.
- scikit-learn documentation: [Clustering](https://scikit-learn.org/stable/modules/clustering.html)
- K-Modes library: [kmodes on PyPI](https://pypi.org/project/kmodes/)

---

## License

This project was developed as an academic assignment. Feel free to use and reference it for learning purposes. If you adapt or extend this work, please provide attribution.

---

<p align="center">
  <strong>Built with Python · scikit-learn · pandas · kmodes</strong><br>
  <em>Exploring the theory, application, and limits of unsupervised learning through clustering.</em>
</p>
