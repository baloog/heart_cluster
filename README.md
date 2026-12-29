# Heart Cluster

**Can groups discovered without heart disease labels help predict those labels for new records?**

I started Heart Cluster as an unsupervised learning experiment. I hid the outcome column in the Cleveland heart disease data and let four algorithms group records using seven measurements and test results. Then I brought the labels back to see what the groups had in common.

In the three-cluster K-means run, **72.4%** of the records in one group had a positive label, compared with **24.8%** in another. That gap of 47.6 percentage points led me to try a prediction experiment. I trained two classifiers with and without the cluster ID as an extra feature.

The result was more modest than the gap suggested. When I fitted the clustering step on training data alone, each classifier got **one more record right out of 60**, and both ROC-AUC scores fell slightly. The groups helped me describe this dataset. I still need stronger evidence that they improve prediction.

[Clustering results](#what-the-clusters-revealed) · [Plots and summaries](#plots-and-cluster-summaries) · [Prediction results](#did-the-cluster-id-help) · [Lessons](#what-i-learned) · [Run locally](#run-locally) · [Data source](#data-and-attribution)

> This is an exploratory machine learning project using historical, labeled records. The cluster IDs have no established clinical meaning. The models have not been validated for diagnosis or individual risk assessment.

## How the project started

Each Cleveland record in the [UCI Heart Disease dataset](https://archive.ics.uci.edu/dataset/45/heart%2Bdisease) has 13 predictors and one outcome. I mapped the original outcome codes 1 through 4 to a positive label (`target = 1`) and kept 0 as the negative label. Every percentage of positive labels in this README describes observed records in a group.

| Step | Records | What changed |
| --- | ---: | --- |
| Load the Cleveland data | 303 | Convert the original outcome to a binary `target`. |
| Keep complete records | 297 | Drop four rows missing `ca` and two missing `thal`. |
| Examine the labels | 297 | 137 positive (46.1%) and 160 negative (53.9%). |

I started with a subset of the available predictors so I could describe each cluster in familiar units.

| Inputs to clustering | Fields | Preparation |
| --- | --- | --- |
| Age, resting blood pressure, serum cholesterol, maximum heart rate achieved | `age`, `trestbps`, `chol`, `thalach` | Standardize each measurement so its units do not dominate distances. |
| Chest pain category, fasting blood sugar indicator, resting ECG category | `cp`, `fbs`, `restecg` | One-hot encode each field so category codes do not imply a numerical distance. |

Those seven fields produced 13 numeric columns after encoding. I fitted the clustering algorithms in that space. I used PCA and t-SNE to visualize the assignments in two dimensions.

## What the clusters revealed

I varied the number of groups (`k`) from two to five for each of three methods. K-means grouped records around centers, Gaussian mixture models assigned records to their most likely component, and Ward agglomerative clustering merged groups to keep the increase in within-group variance small. I also tried DBSCAN, which looks for dense regions and can label observations as noise. That gave me 13 runs to compare.

**K-means with two clusters** had the highest silhouette score (0.1834) and Calinski–Harabasz score (76.97). The silhouette score was still close to zero, suggesting substantial overlap. K-means with four clusters had the lowest Davies–Bouldin score (1.680). These measures favored different levels of detail.

### What changed with a third cluster

The supervised experiment uses `k = 3`. To understand that choice, I compared which records stayed together across two independent K-means fits.

![Overlap between K-means fits. Of 143 records in the first group, 130 stayed together. Of 154 in the other group, 82 and 69 formed the main parts of two separate clusters.](docs/kmeans-overlap.png)

Of the 143 records in the first group, 130 stayed together. The second group split three ways. Of its 154 records, 82 went to cluster 0, 69 to cluster 1 and three to cluster 2. Clusters 0 and 1 were close in average age, yet their average maximum heart rates differed by **28.5 beats per minute**.

| Cluster | Records | Mean age (years) | Resting BP (mmHg) | Cholesterol (mg/dL) | Max heart rate (bpm) | Positive labels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 87 | 59.1 | 127.6 | 235.6 | 124.1 | 63/87 (72.4%) |
| 1 | 77 | 60.6 | 148.8 | 289.3 | 152.6 | 41/77 (53.2%) |
| 2 | 133 | 48.0 | 124.5 | 230.7 | 164.5 | 33/133 (24.8%) |

The measurement columns show group means. Cluster 1 had the highest average blood pressure and cholesterol, while cluster 0 had the highest share of positive labels. That distinction made the three-group view useful for exploration. I treated `k = 3` as one configuration to test, leaving open whether a different value would work better.

<details>
<summary><strong>All 13 clustering runs and how to read the metrics</strong></summary>

Higher silhouette and Calinski–Harabasz scores favor better separation relative to the spread within groups. A lower Davies–Bouldin score favors more compact, distinct groups. The last column is the difference between the highest and lowest percentages of positive labels, in percentage points. It uses the outcome after clustering.

| Algorithm | k | Silhouette ↑ | Davies–Bouldin ↓ | Calinski–Harabasz ↑ | Label gap (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| K-means | 2 | **0.1834** | 1.877 | **76.97** | 41.76 |
| K-means | 3 | 0.1791 | 1.785 | 64.80 | 47.60 |
| K-means | 4 | 0.1723 | **1.680** | 56.87 | 47.56 |
| K-means | 5 | 0.1466 | 1.787 | 50.48 | 54.55 |
| Gaussian mixture | 2 | 0.0950 | 3.897 | 6.48 | 11.50 |
| Gaussian mixture | 3 | 0.0841 | 3.080 | 20.82 | 48.68 |
| Gaussian mixture | 4 | 0.0386 | 3.292 | 12.68 | 62.23 |
| Gaussian mixture | 5 | 0.0140 | 2.430 | 12.05 | 51.53 |
| Ward | 2 | 0.1330 | 2.304 | 50.05 | 44.98 |
| Ward | 3 | 0.1218 | 2.180 | 44.47 | 47.94 |
| Ward | 4 | 0.0975 | 2.172 | 38.82 | 55.14 |
| Ward | 5 | 0.0954 | 2.181 | 35.42 | 55.14 |
| DBSCAN | — | — | — | — | — |

The widest label gap (62.23 points) came from the four-component Gaussian mixture. Its highest positive rate was five out of six records. A single label change in that group would move the rate by 16.7 percentage points.

</details>

**DBSCAN found zero clusters.** All 297 records were labeled as noise. The [original metrics CSV](outputs/metrics/clustering_metrics.csv) counts the noise label as a cluster. The table above leaves those comparisons undefined.

## Plots and cluster summaries

[View the metrics CSV](outputs/metrics/clustering_metrics.csv) · [Browse all 26 plots](outputs/figures/) · [Browse all 43 summaries](outputs/cluster_summaries/)

Each pair shows the same 297 records and cluster assignments in two projections. PCA shows the two directions with the most variation. t-SNE emphasizes local neighborhoods. Colors identify groups within a single fit, so a color can represent a different group in another run.

Select a plot to open it at full size. The links below each pair open the original summaries, with record counts in parentheses. The summaries use “clinically confirmed” for records labeled `target = 1`. I used the labels supplied by the dataset.

### K-means with three clusters

This is the full-dataset fit used to describe the three groups above. The training-only prediction experiment fits its own cluster centers.

| PCA | t-SNE |
| --- | --- |
| [![PCA plot of K-means assignments for k = 3](outputs/figures/pca_kmeans_k3.png)](outputs/figures/pca_kmeans_k3.png) | [![t-SNE plot of K-means assignments for k = 3](outputs/figures/tsne_kmeans_k3.png)](outputs/figures/tsne_kmeans_k3.png) |

[Cluster 0 (87)](outputs/cluster_summaries/kmeans_k3_cluster_0.txt) · [Cluster 1 (77)](outputs/cluster_summaries/kmeans_k3_cluster_1.txt) · [Cluster 2 (133)](outputs/cluster_summaries/kmeans_k3_cluster_2.txt)

<details>
<summary><strong>K-means with 2, 4 and 5 clusters</strong></summary>

The two-cluster fit had the highest silhouette score. With five clusters, the smallest group contained 36 records.

**k = 2**

| PCA | t-SNE |
| --- | --- |
| [![PCA plot of K-means assignments for k = 2](outputs/figures/pca_kmeans_k2.png)](outputs/figures/pca_kmeans_k2.png) | [![t-SNE plot of K-means assignments for k = 2](outputs/figures/tsne_kmeans_k2.png)](outputs/figures/tsne_kmeans_k2.png) |

[Cluster 0 (143)](outputs/cluster_summaries/kmeans_k2_cluster_0.txt) · [Cluster 1 (154)](outputs/cluster_summaries/kmeans_k2_cluster_1.txt)

**k = 4**

| PCA | t-SNE |
| --- | --- |
| [![PCA plot of K-means assignments for k = 4](outputs/figures/pca_kmeans_k4.png)](outputs/figures/pca_kmeans_k4.png) | [![t-SNE plot of K-means assignments for k = 4](outputs/figures/tsne_kmeans_k4.png)](outputs/figures/tsne_kmeans_k4.png) |

[Cluster 0 (57)](outputs/cluster_summaries/kmeans_k4_cluster_0.txt) · [Cluster 1 (81)](outputs/cluster_summaries/kmeans_k4_cluster_1.txt) · [Cluster 2 (114)](outputs/cluster_summaries/kmeans_k4_cluster_2.txt) · [Cluster 3 (45)](outputs/cluster_summaries/kmeans_k4_cluster_3.txt)

**k = 5**

| PCA | t-SNE |
| --- | --- |
| [![PCA plot of K-means assignments for k = 5](outputs/figures/pca_kmeans_k5.png)](outputs/figures/pca_kmeans_k5.png) | [![t-SNE plot of K-means assignments for k = 5](outputs/figures/tsne_kmeans_k5.png)](outputs/figures/tsne_kmeans_k5.png) |

[Cluster 0 (68)](outputs/cluster_summaries/kmeans_k5_cluster_0.txt) · [Cluster 1 (36)](outputs/cluster_summaries/kmeans_k5_cluster_1.txt) · [Cluster 2 (88)](outputs/cluster_summaries/kmeans_k5_cluster_2.txt) · [Cluster 3 (42)](outputs/cluster_summaries/kmeans_k5_cluster_3.txt) · [Cluster 4 (63)](outputs/cluster_summaries/kmeans_k5_cluster_4.txt)

</details>

<details>
<summary><strong>Gaussian mixture models with 2 to 5 components</strong></summary>

The five-component fit produced groups as small as three and six records. In the three-record group, all three chest pain categories tied, although the generated summary lists only one.

**k = 2**

| PCA | t-SNE |
| --- | --- |
| [![PCA plot of Gaussian mixture assignments for k = 2](outputs/figures/pca_gmm_k2.png)](outputs/figures/pca_gmm_k2.png) | [![t-SNE plot of Gaussian mixture assignments for k = 2](outputs/figures/tsne_gmm_k2.png)](outputs/figures/tsne_gmm_k2.png) |

[Cluster 0 (269)](outputs/cluster_summaries/gmm_k2_cluster_0.txt) · [Cluster 1 (28)](outputs/cluster_summaries/gmm_k2_cluster_1.txt)

**k = 3**

| PCA | t-SNE |
| --- | --- |
| [![PCA plot of Gaussian mixture assignments for k = 3](outputs/figures/pca_gmm_k3.png)](outputs/figures/pca_gmm_k3.png) | [![t-SNE plot of Gaussian mixture assignments for k = 3](outputs/figures/tsne_gmm_k3.png)](outputs/figures/tsne_gmm_k3.png) |

[Cluster 0 (131)](outputs/cluster_summaries/gmm_k3_cluster_0.txt) · [Cluster 1 (127)](outputs/cluster_summaries/gmm_k3_cluster_1.txt) · [Cluster 2 (39)](outputs/cluster_summaries/gmm_k3_cluster_2.txt)

**k = 4**

| PCA | t-SNE |
| --- | --- |
| [![PCA plot of Gaussian mixture assignments for k = 4](outputs/figures/pca_gmm_k4.png)](outputs/figures/pca_gmm_k4.png) | [![t-SNE plot of Gaussian mixture assignments for k = 4](outputs/figures/tsne_gmm_k4.png)](outputs/figures/tsne_gmm_k4.png) |

[Cluster 0 (109)](outputs/cluster_summaries/gmm_k4_cluster_0.txt) · [Cluster 1 (6)](outputs/cluster_summaries/gmm_k4_cluster_1.txt) · [Cluster 2 (143)](outputs/cluster_summaries/gmm_k4_cluster_2.txt) · [Cluster 3 (39)](outputs/cluster_summaries/gmm_k4_cluster_3.txt)

**k = 5**

| PCA | t-SNE |
| --- | --- |
| [![PCA plot of Gaussian mixture assignments for k = 5](outputs/figures/pca_gmm_k5.png)](outputs/figures/pca_gmm_k5.png) | [![t-SNE plot of Gaussian mixture assignments for k = 5](outputs/figures/tsne_gmm_k5.png)](outputs/figures/tsne_gmm_k5.png) |

[Cluster 0 (17)](outputs/cluster_summaries/gmm_k5_cluster_0.txt) · [Cluster 1 (140)](outputs/cluster_summaries/gmm_k5_cluster_1.txt) · [Cluster 2 (131)](outputs/cluster_summaries/gmm_k5_cluster_2.txt) · [Cluster 3 (6)](outputs/cluster_summaries/gmm_k5_cluster_3.txt) · [Cluster 4 (3)](outputs/cluster_summaries/gmm_k5_cluster_4.txt)

</details>

<details>
<summary><strong>Ward agglomerative clustering with 2 to 5 clusters</strong></summary>

Compare the four- and five-cluster fits. The 97-record group splits into groups of 72 and 25, while the other three groups retain their sizes.

**k = 2**

| PCA | t-SNE |
| --- | --- |
| [![PCA plot of Ward agglomerative clustering assignments for k = 2](outputs/figures/pca_agglo_k2.png)](outputs/figures/pca_agglo_k2.png) | [![t-SNE plot of Ward agglomerative clustering assignments for k = 2](outputs/figures/tsne_agglo_k2.png)](outputs/figures/tsne_agglo_k2.png) |

[Cluster 0 (160)](outputs/cluster_summaries/agglo_k2_cluster_0.txt) · [Cluster 1 (137)](outputs/cluster_summaries/agglo_k2_cluster_1.txt)

**k = 3**

| PCA | t-SNE |
| --- | --- |
| [![PCA plot of Ward agglomerative clustering assignments for k = 3](outputs/figures/pca_agglo_k3.png)](outputs/figures/pca_agglo_k3.png) | [![t-SNE plot of Ward agglomerative clustering assignments for k = 3](outputs/figures/tsne_agglo_k3.png)](outputs/figures/tsne_agglo_k3.png) |

[Cluster 0 (137)](outputs/cluster_summaries/agglo_k3_cluster_0.txt) · [Cluster 1 (97)](outputs/cluster_summaries/agglo_k3_cluster_1.txt) · [Cluster 2 (63)](outputs/cluster_summaries/agglo_k3_cluster_2.txt)

**k = 4**

| PCA | t-SNE |
| --- | --- |
| [![PCA plot of Ward agglomerative clustering assignments for k = 4](outputs/figures/pca_agglo_k4.png)](outputs/figures/pca_agglo_k4.png) | [![t-SNE plot of Ward agglomerative clustering assignments for k = 4](outputs/figures/tsne_agglo_k4.png)](outputs/figures/tsne_agglo_k4.png) |

[Cluster 0 (97)](outputs/cluster_summaries/agglo_k4_cluster_0.txt) · [Cluster 1 (69)](outputs/cluster_summaries/agglo_k4_cluster_1.txt) · [Cluster 2 (63)](outputs/cluster_summaries/agglo_k4_cluster_2.txt) · [Cluster 3 (68)](outputs/cluster_summaries/agglo_k4_cluster_3.txt)

**k = 5**

| PCA | t-SNE |
| --- | --- |
| [![PCA plot of Ward agglomerative clustering assignments for k = 5](outputs/figures/pca_agglo_k5.png)](outputs/figures/pca_agglo_k5.png) | [![t-SNE plot of Ward agglomerative clustering assignments for k = 5](outputs/figures/tsne_agglo_k5.png)](outputs/figures/tsne_agglo_k5.png) |

[Cluster 0 (63)](outputs/cluster_summaries/agglo_k5_cluster_0.txt) · [Cluster 1 (69)](outputs/cluster_summaries/agglo_k5_cluster_1.txt) · [Cluster 2 (72)](outputs/cluster_summaries/agglo_k5_cluster_2.txt) · [Cluster 3 (68)](outputs/cluster_summaries/agglo_k5_cluster_3.txt) · [Cluster 4 (25)](outputs/cluster_summaries/agglo_k5_cluster_4.txt)

</details>

<details>
<summary><strong>DBSCAN with 297 noise points and zero clusters</strong></summary>

With `eps = 0.5` and `min_samples = 5`, DBSCAN assigned every record the [noise label](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.DBSCAN.html) `-1`. The CSV counts that label as one cluster and reports a zero label gap. The original summary calls it “Cluster -1”. With no clusters to compare, the separation scores and label gap are undefined.

| PCA | t-SNE |
| --- | --- |
| [![PCA plot of all 297 records marked as noise by DBSCAN](outputs/figures/pca_dbscan_k-1.png)](outputs/figures/pca_dbscan_k-1.png) | [![t-SNE plot of all 297 records marked as noise by DBSCAN](outputs/figures/tsne_dbscan_k-1.png)](outputs/figures/tsne_dbscan_k-1.png) |

[Noise (297)](outputs/cluster_summaries/dbscan_k-1_cluster_-1.txt)

</details>

## Did the cluster ID help?

I used the term **phenotype** in the code for a record's K-means cluster ID. The ID is a category. Its number carries no ranking. I compared two versions of each classifier on the same stratified split of 237 training records and 60 test records (32 negative, 28 positive), using seed 42.

- **Baseline** uses all 13 original predictors. In addition to the seven clustering inputs, it uses `sex`, `exang`, `oldpeak`, `slope`, `ca` and `thal`.
- **With phenotype** adds the one-hot encoded `phenotype_id` from K-means with three clusters. This gives the model another way to use measurements it already has.

I tested logistic regression and a random forest with 300 trees. The comparison exposed a problem in how I built the extra feature.

### Where test data slipped in

The [current runner](src/run_supervised.py) calls [the phenotype builder](src/phenotype_feature.py) before [the classifier splits the data](src/supervised_models.py). That means the scaler, category encoder and K-means centers learn from all 297 records, including the 60 reserved for testing. Hiding the outcome prevented direct label leakage, but test measurements still influenced the training features.

I repeated the comparison with the same split, fitting all three steps on the 237 training rows and assigning the test rows to those fixed centers. This follows [scikit-learn's guidance on avoiding data leakage](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage). The **training-only check** below is a separate experiment. The standard command still produces the original results.

| Classifier | Feature setup | Correct / 60 | Accuracy | ROC-AUC |
| --- | --- | ---: | ---: | ---: |
| Logistic regression | Baseline | 49 | 81.7% | 0.9408 |
| Logistic regression | Original phenotype, fitted on all rows | 50 | 83.3% | 0.9375 |
| Logistic regression | Training-only phenotype | 50 | 83.3% | 0.9353 |
| Random forest | Baseline | 51 | 85.0% | 0.9347 |
| Random forest | Original phenotype, fitted on all rows | 50 | 83.3% | 0.9353 |
| Random forest | Training-only phenotype | 52 | 86.7% | 0.9308 |

**Why accuracy and ROC-AUC moved in different directions.** Accuracy counts correct decisions at the classifier's default threshold. ROC-AUC measures how well the model ranks positive records above negative ones across thresholds. A model can get one more decision right while ranking some pairs less accurately.

For logistic regression, the training-only feature reduced false negatives from eight to five, while false positives increased from three to five. The net gain was one correct prediction. Looking at the errors told me more than the change from 81.7% to 83.3%.

<details>
<summary><strong>Reproduce the training-only comparison</strong></summary>

After [setting up the data](#run-locally), run this Python snippet from the repository root. It uses the project's existing evaluator. Both calls reproduce the same split because the row order, targets and training configuration stay fixed. The fitted transformer and K-means model only see training rows during fitting.

```python
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split

from src.preprocessing import build_preprocessor, clean_data, select_features
from src.supervised_models import TrainConfig, train_and_evaluate

df = clean_data(pd.read_csv("data/raw/heart.csv"))
X, y = select_features(df)
cfg = TrainConfig()
train, test = train_test_split(
    X.index, test_size=cfg.test_size, random_state=cfg.random_state, stratify=y
)

pre = build_preprocessor()
km = KMeans(n_clusters=3, n_init=10, random_state=42)
km.fit(pre.fit_transform(X.loc[train]))
df["phenotype_id"] = km.predict(pre.transform(X))

# The evaluator repeats the same split using the same rows, labels and seed.
for use_id in (False, True):
    results = train_and_evaluate(df, "target", use_phenotype=use_id, cfg=cfg)
    for model, scores in results.items():
        print(model, use_id, round(scores["accuracy"], 4), round(scores["roc_auc"], 4))
```

The output columns are model name, whether the ID was included, accuracy as a fraction, and ROC-AUC.

</details>

## What I learned

1. **A useful description can add little to a prediction.** The 47.6-point difference between groups looked large. But the classifiers already had every input used to build the groups. In future feature experiments, I will start with a baseline and ask what information the new feature adds.
2. **The train/test boundary starts before the classifier.** I had focused on keeping `target` out of K-means. I also needed to ask which rows taught the scaler and the cluster centers what “similar” meant. I will put learned transformations inside the validation process from the start.
3. **A percentage needs a denominator.** Five positives out of six gave me the largest rate in the four-component mixture. Reporting counts alongside percentages made it much easier to see which results could change with a single observation.
4. **Preprocessing choices change who gets studied.** I lost six records because of missing values in two fields the clustering step never uses. All 303 records have the seven clustering inputs. Next time I will define the required fields for each question before dropping rows.
5. **An unsuccessful run still needs an accurate explanation.** DBSCAN returned a label for every row, yet it found no groups. I learned to check what the labels mean before counting them or generating summaries.

## What I would do next

- **Make the training-only version the default.** Move the phenotype transformation into the model pipeline and test that held-out rows cannot change the fitted scaler or cluster centers.
- **Measure how much the results vary.** Use repeated stratified cross-validation with identical folds for each comparison. Report paired differences in accuracy, ROC-AUC, sensitivity and specificity, along with their variability.
- **Check whether the groups persist.** Repeat clustering across seeds and resampled records. Compare assignments on shared records with the adjusted Rand index, which accounts for arbitrary cluster numbering.
- **Improve reporting.** Count DBSCAN noise separately, flag tiny groups, handle ties in the summaries and save supervised metrics alongside the clustering results.
- **Test generalization.** Before drawing conclusions beyond Cleveland, evaluate the same feature definitions on an independent cohort with compatible measurements and labels.

## Run locally

I tested the project on Windows with Python 3.13.2, NumPy 2.3.5, pandas 2.3.3, scikit-learn 1.8.0 and Matplotlib 3.10.8. [`requirements.txt`](requirements.txt) lists dependencies without version pins. Other versions may produce slightly different results.

### 1. Create an environment

Open a terminal in the project root. On Windows PowerShell, run the following commands.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS or Linux, use these commands.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 2. Prepare the Cleveland data

If `data/raw/heart.csv` already exists in the project format, skip to step 3. Otherwise, download [processed.cleveland.data from UCI](https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data) and save it in the project root under that exact name. Run the following Python code from the same directory.

```python
from pathlib import Path
import pandas as pd

source = Path("processed.cleveland.data")
columns = "age sex cp trestbps chol fbs restecg thalach exang oldpeak slope ca thal target".split()
df = pd.read_csv(source, names=columns, na_values="?")
assert df.shape == (303, 14) and df.target.isin(range(5)).all()
df["target"] = (df["target"] > 0).astype(int)
dest = Path("data/raw/heart.csv")
dest.parent.mkdir(exist_ok=True, parents=True)
df.to_csv(dest, index=False, mode="x")
```

This creates the expected CSV and refuses to overwrite an existing file. The original UCI outcome of 0 stays 0. Values 1 through 4 become 1. The script preserves missing measurements as blank fields until the project's cleaning step.

### 3. Run the experiments

Run these as modules from the repository root so Python can resolve both `src` and `utils`.

```bash
python -m src.main
python -m src.run_supervised
```

The first command runs the clustering workflow. The second reads the raw CSV independently and prints the original baseline and phenotype comparisons, including confusion matrices and classification reports.

| Location | Contents from the reference run |
| --- | --- |
| `data/processed/heart_clean.csv` | 297 complete rows |
| [`outputs/metrics/clustering_metrics.csv`](outputs/metrics/clustering_metrics.csv) | One row for each of 13 configurations |
| [`outputs/figures/`](outputs/figures/) | 13 PCA plots and 13 t-SNE plots |
| [`outputs/cluster_summaries/`](outputs/cluster_summaries/) | 42 group summaries and one DBSCAN noise summary |
| Terminal | Supervised results for both classifiers, with and without the cluster ID |

The overlap chart in this README uses aggregate counts from the two- and three-cluster K-means fits. It is a separate illustration in `docs/` and is not generated by either command.

## Code guide

| Files | Responsibility |
| --- | --- |
| [main.py](src/main.py) · [helpers.py](utils/helpers.py) | Run clustering, set seeds and resolve project paths. |
| [preprocessing.py](src/preprocessing.py) | Load, clean, select, scale and encode features. |
| [clustering.py](src/clustering.py) · [evaluation.py](src/evaluation.py) | Fit the four clustering methods and compute metrics. |
| [visualization.py](src/visualization.py) · [summarize_clusters.py](src/summarize_clusters.py) | Plot the projections and describe each group in the original units. |
| [phenotype_feature.py](src/phenotype_feature.py) | Assign a K-means cluster ID to each record. |
| [run_supervised.py](src/run_supervised.py) · [supervised_models.py](src/supervised_models.py) | Train and compare logistic regression and random forest models. |

## Data and attribution

Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). [Heart Disease](https://doi.org/10.24432/C52P4X) [Dataset]. UCI Machine Learning Repository.

UCI distributes the [source dataset](https://archive.ics.uci.edu/dataset/45/heart%2Bdisease) under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). This project uses the processed Cleveland subset, adds column names, converts missing markers to blanks, and combines the four positive outcome codes into a single label. The complete-case analysis excludes six incomplete rows.
