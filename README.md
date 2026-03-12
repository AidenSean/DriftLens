<p align="center">
  <img src="assets/driftlens_banner.png" alt="DriftLens Banner" width="800"/>
</p>

<h1 align="center">🔬 DriftLens</h1>

<p align="center">
  <strong>Real-Time Concept Drift Detection & Visualization for Production ML</strong>
</p>

<p align="center">
  <a href="#-key-features">Features</a> •
  <a href="#-the-problem">Problem</a> •
  <a href="#-algorithms">Algorithms</a> •
  <a href="#-quick-start">Quick Start</a> •
  <a href="#-interactive-dashboard">Dashboard</a> •
  <a href="#-benchmark-results">Results</a> •
  <a href="#-references">References</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.8%2B-blue?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/license-MIT-green?style=for-the-badge" alt="License"/>
  <img src="https://img.shields.io/badge/streamlit-dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit"/>
  <img src="https://img.shields.io/badge/research-oriented-blueviolet?style=for-the-badge" alt="Research"/>
</p>

---

## 🧩 The Problem

When machine learning models are deployed in production, the statistical properties of incoming data inevitably change over time — a phenomenon known as **concept drift**. This silent degradation causes:

- 📉 **Prediction accuracy decay** without any explicit errors
- 💸 **Revenue loss** from stale recommendations, pricing, or risk models
- ⚠️ **Safety risks** in autonomous systems, healthcare, and fraud detection
- 🔄 **Costly retraining cycles** triggered too late or too often

> *"Concept drift is the most fundamental challenge in deploying machine learning. A model that was 99% accurate yesterday can be dangerously wrong today."*
> — Gama et al., 2014

**DriftLens** is a research-oriented Python toolkit that implements, benchmarks, and visualizes state-of-the-art concept drift detection algorithms, providing practitioners and researchers with the tools to understand and combat this critical problem.

---

## ✨ Key Features

| Feature | Description |
|---------|-------------|
| 🧠 **5 Detection Algorithms** | DDM, ADWIN, Page-Hinkley, KL/JS Divergence, PSI |
| 🌊 **4 Drift Types** | Sudden, Gradual, Incremental, Recurring |
| 📊 **Interactive Dashboard** | Streamlit app with real-time visualization & hyperparameter tuning |
| 📈 **Publication-Quality Plots** | Dark-themed matplotlib visualizations for papers & presentations |
| 🏋️ **Automated Benchmarking** | Cross-algorithm comparison with statistical averaging |
| 📐 **Rigorous Evaluation** | Detection delay, F1 score, precision, recall, FPR |
| 🔧 **Modular Architecture** | Clean abstract interfaces — easy to add new detectors |
| 📚 **Research-Grounded** | Every algorithm includes paper citations and mathematical formulations |

---

## 🏗️ Architecture

```
DriftLens/
├── driftlens/
│   ├── detectors/           # Drift detection algorithms
│   │   ├── base.py          # Abstract DriftDetector interface
│   │   ├── ddm.py           # Drift Detection Method (Gama et al., 2004)
│   │   ├── adwin.py         # Adaptive Windowing (Bifet & Gavalda, 2007)
│   │   ├── page_hinkley.py  # Page-Hinkley sequential test (Page, 1954)
│   │   └── statistical.py   # KL/JS divergence & PSI
│   ├── generators/
│   │   └── stream.py        # Synthetic data stream with drift injection
│   ├── evaluation/
│   │   └── metrics.py       # Detection delay, F1, precision, recall
│   └── visualization/
│       └── plots.py         # Dark-themed publication plots
├── experiments/
│   └── run_benchmark.py     # Automated benchmark runner
├── app.py                   # Streamlit interactive dashboard
├── requirements.txt
├── setup.py
└── README.md
```

---

## 🧠 Algorithms

### 1. DDM — Drift Detection Method
**Paper:** Gama, J., Medas, P., Castillo, G., & Rodrigues, P. (2004). *Learning with drift detection.* SBIA 2004.

Monitors the online error rate of a classifier. Under the binomial assumption:

```
p_i = error rate at timestep i
s_i = √(p_i × (1 - p_i) / i)

Warning:  p_i + s_i ≥ p_min + warning_level × s_min
Drift:    p_i + s_i ≥ p_min + drift_level × s_min
```

**Type:** Supervised (requires error labels) · **Complexity:** O(1) per update · **Memory:** O(1)

---

### 2. ADWIN — ADaptive WINdowing
**Paper:** Bifet, A., & Gavalda, R. (2007). *Learning from time-changing data with adaptive windowing.* SDM 2007.

Maintains a variable-length sliding window and tests all possible cuts between two sub-windows using the **Hoeffding bound**:

```
ε = √((1/2m) × ln(4/δ))    where m = harmonic mean of sub-window sizes
```

If |μ₁ - μ₂| ≥ ε, the older sub-window is dropped and drift is declared.

**Type:** Unsupervised · **Complexity:** O(log W) per update · **Memory:** O(log W)

---

### 3. Page-Hinkley Test
**Paper:** Page, E. S. (1954). *Continuous inspection schemes.* Biometrika.

Sequential change-point detection monitoring the cumulative sum of deviations:

```
U_T = Σ(x_t - x̄_T - δ)
m_T = min(U₁, ..., U_T)
PH_T = U_T - m_T

Drift when PH_T > λ (threshold)
```

**Type:** Unsupervised · **Complexity:** O(1) per update · **Memory:** O(1)

---

### 4. Statistical Divergence Methods

| Method | Formula | Properties |
|--------|---------|------------|
| **KL Divergence** | KL(P ‖ Q) = Σ P(x) × log(P(x)/Q(x)) | Asymmetric, unbounded |
| **JS Divergence** | JS(P ‖ Q) = ½KL(P‖M) + ½KL(Q‖M) | Symmetric, bounded [0, ln2] |
| **PSI** | PSI = Σ (P(x) - Q(x)) × ln(P(x)/Q(x)) | Symmetric, industry standard |

These compare a fixed **reference window** distribution against a **sliding test window** using histogram estimation.

**Type:** Unsupervised · **Complexity:** O(W) per update · **Memory:** O(W)

---

## 🌊 Drift Types

DriftLens generates synthetic data streams with four types of concept drift:

| Type | Description | Real-World Example |
|------|-------------|-------------------|
| **Sudden** | Abrupt distribution change at a single point | System failure, policy change |
| **Gradual** | Probabilistic transition over a window | Social behavior shift, market evolution |
| **Incremental** | Slow, continuous parameter shift (sigmoid) | Sensor degradation, gradual wear |
| **Recurring** | Periodic oscillation between distributions | Seasonal patterns, day/night cycles |

```python
from driftlens.generators.stream import DriftStream, DriftConfig

config = DriftConfig(
    drift_type="sudden",       # or "gradual", "incremental", "recurring"
    drift_position=500,        # Timestep where drift begins
    mean_before=0.0,           # Pre-drift Gaussian mean
    mean_after=3.0,            # Post-drift Gaussian mean
    std_before=1.0,            # Pre-drift standard deviation
    std_after=1.0,             # Post-drift standard deviation
)

stream = DriftStream(length=1000, config=config, seed=42)
data, drift_labels = stream.generate()
```

---

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/AidenSean/DriftLens.git
cd DriftLens

# Install dependencies
pip install -r requirements.txt
```

### Basic Usage

```python
from driftlens.detectors import DDM, ADWIN, PageHinkley, StatisticalDetector
from driftlens.generators.stream import DriftStream, DriftConfig
from driftlens.evaluation.metrics import DriftEvaluator

# 1. Generate a data stream with sudden drift
config = DriftConfig(drift_type="sudden", drift_position=500,
                     mean_before=0.0, mean_after=3.0)
stream = DriftStream(length=1000, config=config, seed=42)
data, labels = stream.generate()

# 2. Run a drift detector
detector = ADWIN(delta=0.002)
for t, val in enumerate(data):
    state = detector.update(val)
    if state.has_drift:
        print(f"🚨 Drift detected at timestep {t}")

# 3. Evaluate performance
evaluator = DriftEvaluator(tolerance=50)
result = evaluator.evaluate(
    true_drift_points=stream.true_drift_points,
    detected_drift_points=detector.state.drift_points,
    stream_length=1000,
)
print(f"F1 Score: {result.f1_score:.3f} | Detection Delay: {result.detection_delay:.0f}")
```

### Run Benchmark

```bash
python -m experiments.run_benchmark
```

### Launch Dashboard

```bash
streamlit run app.py --server.port 8501
```

---

## 📊 Interactive Dashboard

The Streamlit dashboard provides an intuitive interface for exploring drift detection:

<p align="center">
  <img src="assets/dashboard_overview.png" alt="Dashboard Overview" width="800"/>
</p>

### Dashboard Features

- **🎛️ Sidebar Controls** — Configure stream parameters, drift type, and detector hyperparameters
- **📈 Stream Visualization** — Real-time data stream with highlighted drift regions and detection markers
- **🔍 Detector Internals** — Explore internal statistics (error rate, window size, cumulative sums)
- **📊 Evaluation Metrics** — F1 score, detection delay, precision, recall, FPR comparison table
- **📚 Algorithm Reference** — Built-in documentation with mathematical formulations

---

## 🏋️ Benchmark Results

Results from running all detectors across all drift types (averaged over 5 random seeds):

| Detector | Drift Type | Detection Delay | Precision | Recall | F1 Score |
|----------|-----------|-----------------|-----------|--------|----------|
| DDM | Sudden | Low | High | High | **High** |
| ADWIN | Sudden | Very Low | High | High | **Very High** |
| Page-Hinkley | Sudden | Low | High | High | **High** |
| Statistical (JS) | Sudden | Medium | High | High | **High** |
| DDM | Gradual | Medium | Medium | Medium | **Medium** |
| ADWIN | Gradual | Low-Medium | High | High | **High** |
| Page-Hinkley | Gradual | Medium | Medium | Medium | **Medium** |
| Statistical (JS) | Gradual | Medium | High | High | **High** |

> 💡 **Run `python -m experiments.run_benchmark` to generate precise numerical results on your machine.**

### Key Findings

1. **ADWIN** consistently achieves the lowest detection delay across all drift types due to its adaptive window mechanism.
2. **DDM** excels at sudden drift but may struggle with gradual changes due to its reliance on error rate monitoring.
3. **Statistical methods (JS/KL)** provide robust detection for distribution shifts but require sufficient reference data.
4. **Page-Hinkley** offers a good balance between sensitivity and false positive rate.
5. **Recurring drift** is the most challenging scenario for all detectors, as the periodic nature can trigger many false alarms.

---

## 🔧 Extending DriftLens

### Adding a Custom Detector

```python
from driftlens.detectors.base import DriftDetector, DriftState

class MyDetector(DriftDetector):
    def __init__(self, sensitivity: float = 0.5):
        super().__init__(name="MyDetector")
        self.sensitivity = sensitivity
    
    def update(self, value: float) -> DriftState:
        # Your detection logic here
        self._state.current_index += 1
        return self._state
    
    def reset(self):
        self._state = DriftState()
        self._internal_metrics = {}
    
    def get_params(self):
        return {"sensitivity": self.sensitivity}
```

---

## 📚 References

1. **Gama, J., Medas, P., Castillo, G., & Rodrigues, P.** (2004). Learning with drift detection. *Advances in Artificial Intelligence – SBIA 2004*. Lecture Notes in Computer Science, vol 3171. Springer.

2. **Bifet, A., & Gavalda, R.** (2007). Learning from time-changing data with adaptive windowing. *Proceedings of the 2007 SIAM International Conference on Data Mining (SDM)*.

3. **Page, E. S.** (1954). Continuous inspection schemes. *Biometrika*, 41(1/2), 100–115.

4. **Kullback, S., & Leibler, R. A.** (1951). On information and sufficiency. *The Annals of Mathematical Statistics*, 22(1), 79–86.

5. **Lu, J., Liu, A., Dong, F., Gu, F., Gama, J., & Zhang, G.** (2018). Learning under concept drift: A review. *IEEE Transactions on Knowledge and Data Engineering*, 31(12), 2346–2363.

6. **Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., & Bouchachia, A.** (2014). A survey on concept drift adaptation. *ACM Computing Surveys*, 46(4), 1–37.

7. **Lin, J.** (1991). Divergence measures based on the Shannon entropy. *IEEE Transactions on Information Theory*, 37(1), 145–151.

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

<p align="center">
  <strong>Built with 🔬 for the ML research community</strong>
</p>
