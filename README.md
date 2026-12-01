<div align="center">

![Project banner](assets/banner.svg)

**A research-oriented Python project combining cloud observability, linear algebra, and multivariate anomaly detection.**

![Status](https://img.shields.io/badge/status-in%20development-0EA5E9?style=for-the-badge&logo=github)
![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Math](https://img.shields.io/badge/core%20method-PCA-8B5CF6?style=for-the-badge)
![Focus](https://img.shields.io/badge/domain-cloud%20infrastructure-0891B2?style=for-the-badge&logo=icloud&logoColor=white)

[Overview](#overview) · [Architecture](#system-architecture) · [Mathematics](#mathematical-foundation) · [Roadmap](#development-roadmap)

</div>


> A mathematical and data-driven approach to identifying unusual behavior in cloud infrastructure through Principal Component Analysis (PCA).

**Status:** In Development

## Overview

Modern cloud infrastructures generate large volumes of monitoring data, including CPU utilization, memory consumption, disk activity, network traffic, and application latency.

Analyzing these metrics independently can make it difficult to identify unusual relationships between infrastructure resources.

This project aims to develop a multivariate anomaly detection system using **Principal Component Analysis (PCA)**. The system learns normal infrastructure behavior from historical monitoring data and identifies observations that deviate from the learned statistical patterns.

The primary objective is to implement PCA mathematically from scratch, evaluate its anomaly detection capabilities, and demonstrate the results through an interactive monitoring dashboard.

## Objectives

- Understand and implement PCA using linear algebra.
- Generate realistic cloud infrastructure monitoring datasets.
- Analyze correlations between infrastructure metrics.
- Detect multivariate anomalies using PCA reconstruction error.
- Investigate Hotelling's T-squared statistic.
- Evaluate detection performance using statistical metrics.
- Compare the custom implementation against Scikit-learn.
- Build an interactive monitoring dashboard.
- Develop a reproducible and well-tested software project.

## System Architecture

The proposed pipeline separates data ingestion, preprocessing, model fitting, anomaly scoring, evaluation, and presentation.

<div align="center">

![System architecture](assets/architecture.svg)

*Figure 1. Proposed end-to-end architecture. Components are planned and will be implemented incrementally.*

</div>

### PCA processing workflow

<div align="center">

![PCA mathematical workflow](assets/pca-workflow.svg)

*Figure 2. Mathematical workflow from standardized telemetry to reconstruction-error scoring.*

</div>

### Example infrastructure telemetry

<div align="center">

![Illustrative infrastructure telemetry](assets/illustrative-metrics.svg)

*Figure 3. Synthetic illustrative time series showing an injected CPU spike. This is a design illustration, not a measured result or model evaluation.*

</div>


### PCA projection concept

<div align="center">

![Illustrative PCA projection](assets/pca-projection.svg)

*Figure 4. Conceptual two-component projection with a normal cluster and synthetic outliers. Not model output.*

</div>

### Reconstruction-error threshold concept

<div align="center">

![Illustrative reconstruction error](assets/reconstruction-error.svg)

*Figure 5. Synthetic anomaly-score illustration showing a validation threshold. Not measured performance.*

</div>

## Mathematical Foundation

The project uses Principal Component Analysis to identify the dominant statistical patterns in normal infrastructure behavior.

### 1. Data Representation

Let the infrastructure dataset be represented by the matrix:

$$
X \in \mathbb{R}^{n \times m}
$$

where:
- $n$ is the number of observations.
- $m$ is the number of monitoring metrics.

### 2. Standardization

Each metric is standardized using its mean and standard deviation:

$$
Z_{ij} = \frac{X_{ij} - \mu_j}{\sigma_j}
$$

where $\mu_j$ and $\sigma_j$ are the mean and standard deviation of metric $j$, respectively.

### 3. Covariance Matrix

The covariance matrix describes the relationships between the standardized metrics:

$$
C = \frac{1}{n-1} Z^T Z
$$

### 4. Eigenvalue Decomposition

The eigenvalues and eigenvectors of the covariance matrix satisfy:

$$
C v_i = \lambda_i v_i
$$

Eigenvectors define the principal directions, while their corresponding eigenvalues indicate the variance captured along those directions.

### 5. Dimensionality Reduction

The $k$ eigenvectors associated with the largest eigenvalues are assembled into the projection matrix $V_k$:

$$
T = Z V_k
$$

This projects the standardized observations into a lower-dimensional principal-component space.

### 6. Reconstruction

The projected data is mapped back into the original feature space:

$$
\hat{Z} = T V_k^T
$$

### 7. Reconstruction Error

The squared prediction error (SPE) for observation $i$ is calculated as:

$$
SPE_i = \sum_{j=1}^{m} \left( Z_{ij} - \hat{Z}_{ij} \right)^2
$$

A large reconstruction error indicates that an observation is poorly represented by the retained principal components and may therefore be anomalous.

### 8. Anomaly Classification

A detection threshold is estimated using normal validation observations:

$$
SPE_i > \text{Threshold} \;\Longrightarrow\; \text{Anomaly}
$$

An observation is flagged as a potential anomaly when its SPE exceeds this threshold.

### 9. Hotelling's $T^2$ Statistic

The project will also investigate Hotelling's $T^2$ statistic, which measures how far an observation lies from the center of the retained principal-component space. It complements SPE by detecting unusual observations that may still lie close to the PCA subspace.

## Infrastructure Metrics

The initial dataset will include:

| Metric | Description |
|---|---|
| CPU Utilization | Percentage of CPU usage |
| Memory Utilization | Percentage of memory consumption |
| Disk I/O | Disk read/write activity |
| Network Throughput | Incoming and outgoing network traffic |
| Request Latency | Application response time |
| Request Rate | Number of requests over time |

## Anomaly Scenarios

The simulator will generate normal infrastructure behavior and controlled anomalous scenarios.

1. **CPU Overload:** Unusually high CPU utilization.
2. **Memory Leak:** Gradually increasing memory consumption.
3. **Network Anomaly:** Unexpected network traffic spikes.
4. **Disk I/O Anomaly:** Unusual disk activity.
5. **Latency Anomaly:** Unexpected application response delays.
6. **Multivariate Anomaly:** Unusual combinations of individually plausible metric values.

Both point anomalies and contextual anomalies will be investigated.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| NumPy | Matrix operations and eigenvalue decomposition |
| Pandas | Dataset processing |
| Scikit-learn | Independent PCA comparison and baseline |
| Matplotlib | Statistical visualization |
| Seaborn | Exploratory data visualization |
| Streamlit | Interactive dashboard |
| Pytest | Automated testing |
| Git & GitHub | Version control and collaboration |
| GitHub Actions | Continuous integration |

## Project Structure

The repository is organized into focused layers: data generation, PCA and detection logic, analysis, visualization, and automated tests.

<div align="center">

![Color-coded project structure](assets/project-structure.svg)

*Figure 6. Color-coded map of the planned repository modules. The exact file tree is shown below.*

</div>

<details>
<summary><strong>Expand the complete directory tree</strong></summary>

```bash
Intelligent-Cloud-Infrastructure-Anomaly-Detection-Using-PCA/
├── README.md
├── requirements.txt
├── pyproject.toml
├── LICENSE
├── .gitignore
├── configs/
│   └── config.yaml
├── data/
│   ├── raw/
│   ├── processed/
│   └── README.md
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_pca_mathematics.ipynb
│   └── 03_anomaly_analysis.ipynb
├── src/
│   ├── data/
│   │   ├── generator.py
│   │   └── preprocessing.py
│   ├── pca/
│   │   └── pca.py
│   ├── detection/
│   │   ├── scoring.py
│   │   └── threshold.py
│   ├── evaluation/
│   │   └── metrics.py
│   └── visualization/
│       └── plots.py
├── dashboard/
│   └── app.py
├── tests/
│   ├── test_preprocessing.py
│   ├── test_pca.py
│   ├── test_detection.py
│   └── test_evaluation.py
├── reports/
│   └── figures/
├── assets/
│   ├── banner.svg
│   ├── architecture.svg
│   ├── pca-workflow.svg
│   ├── illustrative-metrics.svg
│   ├── pca-projection.svg
│   ├── reconstruction-error.svg
│   └── project-structure.svg
├── docs/
│   └── diagrams/
│       ├── architecture.mmd
│       └── pca-workflow.mmd
└── .github/
    └── workflows/
        └── tests.yml
```

</details>

**How to read the structure**

- **src/** — reusable application logic and mathematical implementation.
- **notebooks/** — exploration and step-by-step mathematical experiments.
- **dashboard/, assets/, and docs/** — interactive presentation and visual resources.
- **data/** — raw and processed datasets.
- **tests/ and configs/** — validation and reproducible settings.
- **.github/ and root files** — automation, dependencies, and project metadata.

## Visual Assets and Editable Diagrams

The repository includes scalable vector graphics (SVG) for crisp rendering in GitHub and documentation, plus editable Mermaid source files:

- `assets/banner.svg` — README project banner.
- `assets/architecture.svg` — system architecture diagram.
- `assets/pca-workflow.svg` — mathematical processing pipeline.
- `assets/illustrative-metrics.svg` — synthetic infrastructure telemetry example.
- `assets/pca-projection.svg` — conceptual PCA feature-space illustration.
- `assets/reconstruction-error.svg` — conceptual SPE threshold illustration.
- `assets/project-structure.svg` — color-coded map of the repository architecture.
- `docs/diagrams/architecture.mmd` — editable architecture source.
- `docs/diagrams/pca-workflow.mmd` — editable PCA workflow source.

All example charts are explicitly illustrative. Replace them with plots generated from reproducible experiments once the data pipeline and detector are implemented.

## Development Roadmap

| Phase | Description | Status |
|---|---|---|
| 1 | Environment and project setup | Planned |
| 2 | Infrastructure dataset generation | Planned |
| 3 | PCA mathematical implementation | Planned |
| 4 | Anomaly scoring and detection | Planned |
| 5 | Experimental evaluation | Planned |
| 6 | Interactive dashboard | Planned |
| 7 | Testing and documentation | Planned |

## Experimental Evaluation

The system will be evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- False Positive Rate
- ROC-AUC
- PR-AUC

Additional experiments will investigate:

- Different numbers of principal components.
- Different anomaly detection thresholds.
- Different anomaly types and severities.
- The effect of correlated infrastructure metrics.
- PCA versus individual-metric Z-score detection.
- Custom PCA versus Scikit-learn PCA.

The training dataset will contain normal observations, while labeled anomalies will be introduced into validation and test datasets to enable controlled evaluation.

No performance results will be reported until experiments have actually been conducted.

## Installation

Clone the repository:

```bash
git clone https://github.com/hananbahi527/Intelligent-Cloud-Infrastructure-Anomaly-Detection-Using-PCA.git

cd Intelligent-Cloud-Infrastructure-Anomaly-Detection-Using-PCA
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the Project

The execution commands will be added as the corresponding modules are implemented.

The intended workflow is:

1. Generate infrastructure monitoring data.
2. Preprocess and standardize the dataset.
3. Train the PCA model using normal observations.
4. Calculate anomaly scores.
5. Evaluate detection performance.
6. Launch the Streamlit dashboard.

## Research Questions

1. Can PCA identify unusual relationships between cloud infrastructure metrics?
2. How does the number of retained principal components affect anomaly detection?
3. How sensitive is reconstruction error to different anomaly types?
4. How does PCA compare with independent univariate detection methods?
5. Can combining reconstruction error and Hotelling's $T^2$ improve detection coverage?

## Limitations

- PCA primarily captures linear relationships.
- The learned normal behavior may change over time.
- Poorly selected thresholds can produce false positives.
- Synthetic data cannot fully represent production infrastructure.
- Reconstruction error alone may miss anomalies within the retained PCA subspace.

## Future Improvements

- Integration with Prometheus metrics.
- Real-time monitoring and anomaly detection.
- Docker-based deployment.
- Multi-server infrastructure monitoring.
- Adaptive PCA for changing workloads.
- Alerting and incident reporting.

## References

1. [Principal Component Analysis — Scikit-learn Documentation](https://scikit-learn.org/stable/modules/decomposition.html#pca)
2. [PCA-Based Anomaly Detection — Microsoft Documentation](https://docs.azure.cn/en-us/machine-learning/component-reference/pca-based-anomaly-detection?view=azureml-api-2)
3. [Adaptive Anomaly Detection in Cloud Using Robust and Scalable PCA — IEEE](https://ieeexplore.ieee.org/abstract/document/7904276)
4. [NumPy Documentation](https://numpy.org/doc/stable/)

## License

This project is intended for educational and research purposes. The repository license will be selected during project setup.

---

**Project Focus:** Linear Algebra · Principal Component Analysis · Cloud Infrastructure · Statistical Anomaly Detection · Python Engineering
