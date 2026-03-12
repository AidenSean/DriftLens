"""
DriftLens — Interactive Concept Drift Detection Dashboard.

A Streamlit-based interactive application for exploring and comparing
concept drift detection algorithms on synthetic data streams.

Launch with:
    streamlit run app.py --server.port 8501
"""

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import time
from io import BytesIO

from driftlens.detectors import DDM, ADWIN, PageHinkley, StatisticalDetector
from driftlens.generators.stream import DriftStream, DriftConfig
from driftlens.evaluation.metrics import DriftEvaluator
from driftlens.visualization.plots import DriftPlotter, COLORS, DETECTOR_COLORS

# ─────────────────────────────────────────────────────────────────────────────
# Page Config & Custom CSS
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="DriftLens — Concept Drift Detection",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    * {
        font-family: 'Inter', sans-serif;
    }
    
    .main {
        background-color: #0f0f1a;
    }
    
    .stApp {
        background: linear-gradient(135deg, #0f0f1a 0%, #1a1a2e 50%, #16213e 100%);
    }
    
    .stSidebar {
        background: linear-gradient(180deg, #1a1a2e 0%, #0f0f1a 100%);
    }
    
    h1 {
        background: linear-gradient(135deg, #4ECDC4, #44A08D);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
        font-size: 2.5rem !important;
    }
    
    h2 {
        color: #4ECDC4 !important;
        font-weight: 600;
    }
    
    h3 {
        color: #88D8C0 !important;
        font-weight: 500;
    }
    
    .metric-card {
        background: linear-gradient(145deg, #1e1e3a, #252548);
        border: 1px solid rgba(78, 205, 196, 0.2);
        border-radius: 16px;
        padding: 20px;
        margin: 8px 0;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 12px 40px rgba(78, 205, 196, 0.15);
    }
    
    .metric-value {
        font-size: 2.2rem;
        font-weight: 700;
        background: linear-gradient(135deg, #4ECDC4, #44A08D);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    .metric-label {
        font-size: 0.85rem;
        color: #888;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-top: 4px;
    }
    
    .drift-tag {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        margin: 2px;
    }
    
    .drift-tag.sudden {
        background: rgba(231, 76, 60, 0.2);
        color: #E74C3C;
        border: 1px solid rgba(231, 76, 60, 0.3);
    }
    
    .drift-tag.gradual {
        background: rgba(243, 156, 18, 0.2);
        color: #F39C12;
        border: 1px solid rgba(243, 156, 18, 0.3);
    }
    
    .drift-tag.incremental {
        background: rgba(52, 152, 219, 0.2);
        color: #3498DB;
        border: 1px solid rgba(52, 152, 219, 0.3);
    }
    
    .drift-tag.recurring {
        background: rgba(155, 89, 182, 0.2);
        color: #9B59B6;
        border: 1px solid rgba(155, 89, 182, 0.3);
    }
    
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background-color: rgba(78, 205, 196, 0.1);
        border-radius: 8px;
        padding: 8px 16px;
        border: 1px solid rgba(78, 205, 196, 0.15);
    }
    
    .stTabs [aria-selected="true"] {
        background-color: rgba(78, 205, 196, 0.25) !important;
        border: 1px solid rgba(78, 205, 196, 0.4) !important;
    }
    
    .info-box {
        background: linear-gradient(135deg, rgba(78, 205, 196, 0.08), rgba(68, 160, 141, 0.05));
        border: 1px solid rgba(78, 205, 196, 0.2);
        border-radius: 12px;
        padding: 16px;
        margin: 12px 0;
    }
    
    /* Streamlit overrides */
    .stSlider > div > div > div > div {
        background-color: #4ECDC4;
    }
    
    div[data-testid="stMetricValue"] {
        font-size: 1.6rem;
    }
    
    .stSelectbox label, .stSlider label, .stMultiSelect label {
        color: #88D8C0 !important;
        font-weight: 500;
    }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar Configuration
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("# 🔬 DriftLens")
    st.markdown("*Concept Drift Detection Toolkit*")
    st.markdown("---")
    
    st.markdown("### 📊 Stream Configuration")
    
    stream_length = st.slider(
        "Stream Length",
        min_value=500, max_value=5000, value=1000, step=100,
        help="Total number of observations in the data stream."
    )
    
    drift_type = st.selectbox(
        "Drift Type",
        ["sudden", "gradual", "incremental", "recurring"],
        index=0,
        help="Type of concept drift to inject into the stream."
    )
    
    drift_position = st.slider(
        "Drift Position",
        min_value=100,
        max_value=stream_length - 100,
        value=stream_length // 2,
        step=50,
        help="Timestep where drift begins."
    )
    
    st.markdown("---")
    st.markdown("### 🎯 Distribution Parameters")
    
    col1, col2 = st.columns(2)
    with col1:
        mean_before = st.number_input("Mean (before)", value=0.0, step=0.5)
        std_before = st.number_input("Std (before)", value=1.0, step=0.1, min_value=0.1)
    with col2:
        mean_after = st.number_input("Mean (after)", value=3.0, step=0.5)
        std_after = st.number_input("Std (after)", value=1.0, step=0.1, min_value=0.1)
    
    if drift_type in ["gradual", "incremental"]:
        drift_width = st.slider(
            "Drift Width (transition window)",
            min_value=10, max_value=500, value=100, step=10,
        )
    else:
        drift_width = 100
    
    if drift_type == "recurring":
        recurrence_period = st.slider(
            "Recurrence Period",
            min_value=50, max_value=500, value=200, step=25,
        )
    else:
        recurrence_period = 300
    
    seed = st.number_input("Random Seed", value=42, step=1, min_value=0)
    
    st.markdown("---")
    st.markdown("### 🧠 Detector Selection")
    
    selected_detectors = st.multiselect(
        "Detectors",
        ["DDM", "ADWIN", "Page-Hinkley", "Statistical (JS)", "Statistical (KL)", "Statistical (PSI)"],
        default=["DDM", "ADWIN", "Page-Hinkley", "Statistical (JS)"],
    )
    
    st.markdown("---")
    st.markdown("### ⚙️ Detector Hyperparameters")
    
    with st.expander("DDM Settings"):
        ddm_warning = st.slider("Warning Level (σ)", 1.0, 5.0, 2.0, 0.1, key="ddm_w")
        ddm_drift = st.slider("Drift Level (σ)", 1.0, 6.0, 3.0, 0.1, key="ddm_d")
    
    with st.expander("ADWIN Settings"):
        adwin_delta = st.slider("Delta (confidence)", 0.0001, 0.1, 0.002, 0.0001, 
                                format="%.4f", key="adwin_d")
    
    with st.expander("Page-Hinkley Settings"):
        ph_threshold = st.slider("Threshold (λ)", 5.0, 200.0, 50.0, 5.0, key="ph_t")
        ph_delta = st.slider("Delta (min change)", 0.001, 0.1, 0.005, 0.001,
                             format="%.3f", key="ph_d")
    
    with st.expander("Statistical Settings"):
        stat_threshold = st.slider("Divergence Threshold", 0.01, 1.0, 0.1, 0.01, key="stat_t")
        stat_ref_window = st.slider("Reference Window", 50, 500, 200, 25, key="stat_rw")
        stat_test_window = st.slider("Test Window", 25, 300, 100, 25, key="stat_tw")


# ─────────────────────────────────────────────────────────────────────────────
# Main Content
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("# 🔬 DriftLens")
st.markdown("### Real-Time Concept Drift Detection & Visualization")
st.markdown("")

# Info section
drift_descriptions = {
    "sudden": "**Sudden Drift** — An abrupt, instantaneous change in the data distribution at a single point in time. Common in system failures or policy changes.",
    "gradual": "**Gradual Drift** — A probabilistic transition where samples from the new distribution gradually replace the old over a window. Models social or behavioral shifts.",
    "incremental": "**Incremental Drift** — A slow, continuous shift in distribution parameters (sigmoid-shaped). Typical in sensor degradation or market evolution.",
    "recurring": "**Recurring Drift** — A periodic oscillation between distributions. Seen in seasonal phenomena, day/night cycles, or economic cycles.",
}

st.markdown(f"""
<div class="info-box">
{drift_descriptions[drift_type]}
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Generate Data Stream
# ─────────────────────────────────────────────────────────────────────────────

config = DriftConfig(
    drift_type=drift_type,
    drift_position=drift_position,
    drift_width=drift_width,
    mean_before=mean_before,
    std_before=std_before,
    mean_after=mean_after,
    std_after=std_after,
    recurrence_period=recurrence_period,
)

stream = DriftStream(length=stream_length, config=config, seed=int(seed))
data, drift_labels = stream.generate()
error_data, _ = stream.generate_error_stream(base_error_rate=0.1, drift_error_rate=0.4)

# ─────────────────────────────────────────────────────────────────────────────
# Run Detectors
# ─────────────────────────────────────────────────────────────────────────────

def create_detector(name):
    """Factory for creating detector instances."""
    if name == "DDM":
        return DDM(warning_level=ddm_warning, drift_level=ddm_drift)
    elif name == "ADWIN":
        return ADWIN(delta=adwin_delta)
    elif name == "Page-Hinkley":
        return PageHinkley(threshold=ph_threshold, delta_ph=ph_delta)
    elif name.startswith("Statistical"):
        method = name.split("(")[1].rstrip(")")
        return StatisticalDetector(
            method=method.lower(), threshold=stat_threshold,
            reference_window_size=stat_ref_window, test_window_size=stat_test_window,
        )


detectors = {}
detections = {}
detector_metrics = {}

for det_name in selected_detectors:
    det = create_detector(det_name)
    
    # Use error stream for DDM, raw data for others
    stream_to_use = error_data if det_name == "DDM" else data
    
    for val in stream_to_use:
        det.update(float(val))
    
    detectors[det_name] = det
    detections[det_name] = det.state.drift_points
    detector_metrics[det_name] = det.internal_metrics

# ─────────────────────────────────────────────────────────────────────────────
# Tabs
# ─────────────────────────────────────────────────────────────────────────────

tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Stream & Detections",
    "🔍 Detector Internals",
    "📊 Evaluation Metrics",
    "📚 Algorithm Reference",
])

with tab1:
    st.markdown("## Data Stream with Drift Detection")
    
    # Summary metrics
    cols = st.columns(4)
    
    drift_tag_class = drift_type
    cols[0].markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{stream_length:,}</div>
        <div class="metric-label">Stream Length</div>
    </div>
    """, unsafe_allow_html=True)
    
    cols[1].markdown(f"""
    <div class="metric-card">
        <div class="metric-value"><span class="drift-tag {drift_tag_class}">{drift_type.upper()}</span></div>
        <div class="metric-label">Drift Type</div>
    </div>
    """, unsafe_allow_html=True)
    
    cols[2].markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{drift_position}</div>
        <div class="metric-label">True Drift Position</div>
    </div>
    """, unsafe_allow_html=True)
    
    total_detections = sum(len(d) for d in detections.values())
    cols[3].markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{total_detections}</div>
        <div class="metric-label">Total Detections</div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("")
    
    # Main stream plot
    plotter = DriftPlotter()
    fig = plotter.plot_stream_with_detections(
        data=data,
        drift_labels=drift_labels,
        detections=detections,
        title=f"Data Stream — {drift_type.title()} Drift at t={drift_position}",
        true_drift_points=stream.true_drift_points,
    )
    st.pyplot(fig)
    plt.close(fig)
    
    # Detection summary table
    st.markdown("### Detection Summary")
    for det_name, det_pts in detections.items():
        color = DETECTOR_COLORS.get(det_name, "#FFFFFF")
        n_det = len(det_pts)
        first_det = det_pts[0] if det_pts else "—"
        st.markdown(
            f"<span style='color:{color};font-weight:600'>●</span> **{det_name}**: "
            f"{n_det} detection(s), first at t={first_det}",
            unsafe_allow_html=True
        )


with tab2:
    st.markdown("## Detector Internal Metrics")
    st.markdown("Explore the internal statistics of each detector to understand how they track and detect drift.")
    
    for det_name in selected_detectors:
        if det_name in detector_metrics and detector_metrics[det_name]:
            st.markdown(f"### {det_name}")
            
            fig = plotter.plot_detector_internals(
                detector_name=det_name,
                metrics=detector_metrics[det_name],
                drift_points=detections.get(det_name, []),
                true_drift_points=stream.true_drift_points,
            )
            st.pyplot(fig)
            plt.close(fig)
            st.markdown("---")


with tab3:
    st.markdown("## Evaluation Metrics")
    
    evaluator = DriftEvaluator(tolerance=50)
    eval_results = []
    
    for det_name in selected_detectors:
        result = evaluator.evaluate(
            true_drift_points=stream.true_drift_points,
            detected_drift_points=detections.get(det_name, []),
            stream_length=stream_length,
            detector_name=det_name,
            drift_type=drift_type,
        )
        eval_results.append(result.to_dict())
    
    if eval_results:
        # Metrics cards
        st.markdown("### Per-Detector Performance")
        
        for result in eval_results:
            cols = st.columns(5)
            det_name = result["Detector"]
            color = DETECTOR_COLORS.get(det_name, "#4ECDC4")
            
            cols[0].markdown(f"<span style='color:{color};font-size:1.1rem;font-weight:600'>{det_name}</span>", unsafe_allow_html=True)
            cols[1].metric("Detection Delay", result["Detection Delay"])
            cols[2].metric("Precision", result["Precision"])
            cols[3].metric("Recall", result["Recall"])
            cols[4].metric("F1 Score", result["F1 Score"])
        
        st.markdown("---")
        
        # Summary table
        st.markdown("### Comparison Table")
        import pandas as pd
        df = pd.DataFrame(eval_results)
        st.dataframe(df, use_container_width=True, hide_index=True)
        
        # Bar chart comparison
        st.markdown("### F1 Score Comparison")
        fig = plotter.plot_benchmark_comparison(
            results=eval_results,
            metric="F1 Score",
        )
        st.pyplot(fig)
        plt.close(fig)


with tab4:
    st.markdown("## Algorithm Reference")
    st.markdown("---")
    
    st.markdown("""
    ### DDM — Drift Detection Method
    
    **Reference:** Gama, J., Medas, P., Castillo, G., & Rodrigues, P. (2004). *Learning with drift detection.* SBIA 2004.
    
    DDM monitors the error rate of a classifier over time. Under the assumption that the error rate 
    follows a binomial distribution, it computes:
    
    - **p_i** = error rate at timestep i
    - **s_i** = standard deviation = √(p_i × (1 - p_i) / i)
    
    Drift is detected when p_i + s_i exceeds p_min + k × s_min.
    
    **Best for:** Supervised detection with binary error indicators. Fast, low memory.
    
    ---
    
    ### ADWIN — ADaptive WINdowing
    
    **Reference:** Bifet, A., & Gavalda, R. (2007). *Learning from time-changing data with adaptive windowing.* SDM 2007.
    
    ADWIN maintains a variable-length window and checks all possible partitions into two sub-windows.
    If the difference between sub-window means exceeds the Hoeffding bound, drift is signaled 
    and the older sub-window is dropped.
    
    **Best for:** Unsupervised detection on continuous streams. Adaptive window size.
    
    ---
    
    ### Page-Hinkley Test
    
    **Reference:** Page, E. S. (1954). *Continuous inspection schemes.* Biometrika.
    
    A sequential change-point test that monitors the cumulative sum of deviations from the running mean.
    The PH statistic is:
    
    - U_T = Σ(x_t - x̄_T - δ)
    - PH_T = U_T - min(U_t)
    
    Drift when PH_T > λ (threshold).
    
    **Best for:** Detecting shifts in the mean of continuous signals. Classic and well-understood.
    
    ---
    
    ### Statistical Divergence Methods
    
    **KL Divergence (Kullback-Leibler):**
    KL(P ‖ Q) = Σ P(x) × log(P(x) / Q(x))
    
    **JS Divergence (Jensen-Shannon):**
    JS(P ‖ Q) = ½ × KL(P ‖ M) + ½ × KL(Q ‖ M), where M = ½(P + Q)
    
    **PSI (Population Stability Index):**
    PSI = Σ (P(x) - Q(x)) × ln(P(x) / Q(x))
    
    These methods compare reference and test window distributions using histogram estimation.
    
    **Best for:** Detecting arbitrary distributional changes, including variance shifts and multimodality.
    """)


# ─────────────────────────────────────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:#666;font-size:0.85rem;'>"
    "🔬 DriftLens v1.0.0 — Research-oriented Concept Drift Detection Toolkit "
    "| Built with Streamlit & Matplotlib"
    "</div>",
    unsafe_allow_html=True
)
