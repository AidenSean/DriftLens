"""
Publication-Quality Visualization for Concept Drift Detection.

Provides Matplotlib-based plotting utilities for visualizing data streams,
drift detection events, and comparative benchmark results.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from typing import Dict, List, Optional, Tuple, Any

# Style configuration for a research-publication aesthetic
COLORS = {
    "stream": "#4ECDC4",
    "drift_region": "#FF6B6B",
    "drift_point": "#C0392B",
    "warning_point": "#F39C12",
    "in_control": "#2ECC71",
    "ddm": "#3498DB",
    "adwin": "#E74C3C",
    "page_hinkley": "#9B59B6",
    "statistical": "#F39C12",
    "background": "#1a1a2e",
    "grid": "#2a2a4e",
    "text": "#E8E8E8",
}

DETECTOR_COLORS = {
    "DDM": "#3498DB",
    "ADWIN": "#E74C3C",
    "Page-Hinkley": "#9B59B6",
    "Statistical (KL)": "#F39C12",
    "Statistical (JS)": "#2ECC71",
    "Statistical (PSI)": "#E91E63",
}


def _apply_dark_style(fig, axes):
    """Apply a consistent dark theme to the figure."""
    fig.patch.set_facecolor(COLORS["background"])
    if not isinstance(axes, np.ndarray):
        axes = [axes]
    else:
        axes = axes.flatten()
    
    for ax in axes:
        ax.set_facecolor(COLORS["background"])
        ax.tick_params(colors=COLORS["text"], which='both')
        ax.xaxis.label.set_color(COLORS["text"])
        ax.yaxis.label.set_color(COLORS["text"])
        ax.title.set_color(COLORS["text"])
        for spine in ax.spines.values():
            spine.set_color(COLORS["grid"])
        ax.grid(True, alpha=0.15, color=COLORS["grid"])


class DriftPlotter:
    """
    Visualization toolkit for concept drift detection experiments.
    
    Example:
        >>> plotter = DriftPlotter()
        >>> fig = plotter.plot_stream_with_detections(
        ...     data=stream_data,
        ...     drift_labels=labels,
        ...     detections={"DDM": [510], "ADWIN": [505]},
        ...     title="Sudden Drift Detection"
        ... )
        >>> fig.savefig("drift_plot.png", dpi=150, bbox_inches='tight')
    """
    
    @staticmethod
    def plot_stream_with_detections(
        data: np.ndarray,
        drift_labels: np.ndarray,
        detections: Dict[str, List[int]],
        title: str = "Data Stream with Drift Detection",
        true_drift_points: Optional[List[int]] = None,
        figsize: Tuple[int, int] = (14, 6),
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """
        Plot a data stream with highlighted drift regions and detection markers.
        
        Args:
            data: The raw data stream.
            drift_labels: Binary array marking drift regions.
            detections: Dict mapping detector names to lists of detected drift points.
            title: Plot title.
            true_drift_points: Optional list of actual drift point locations.
            figsize: Figure size in inches.
            save_path: Optional file path to save the figure.
        
        Returns:
            matplotlib Figure object.
        """
        fig, ax = plt.subplots(figsize=figsize)
        _apply_dark_style(fig, ax)
        
        timesteps = np.arange(len(data))
        
        # Highlight drift regions
        drift_starts = []
        drift_ends = []
        in_drift = False
        for i, label in enumerate(drift_labels):
            if label == 1 and not in_drift:
                drift_starts.append(i)
                in_drift = True
            elif label == 0 and in_drift:
                drift_ends.append(i)
                in_drift = False
        if in_drift:
            drift_ends.append(len(data))
        
        for start, end in zip(drift_starts, drift_ends):
            ax.axvspan(start, end, alpha=0.15, color=COLORS["drift_region"], 
                      label="_drift_region" if start != drift_starts[0] else "Drift Region")
        
        # Plot data stream
        ax.plot(timesteps, data, color=COLORS["stream"], alpha=0.6, linewidth=0.5, label="Data Stream")
        
        # Moving average for clarity
        window = min(50, len(data) // 10)
        if window > 1:
            moving_avg = np.convolve(data, np.ones(window) / window, mode='valid')
            ax.plot(np.arange(window - 1, len(data)), moving_avg, 
                   color=COLORS["stream"], linewidth=2.0, alpha=0.9, label="Moving Average")
        
        # Plot true drift points
        if true_drift_points:
            for tp in true_drift_points:
                ax.axvline(x=tp, color=COLORS["drift_point"], linestyle='--', 
                          linewidth=2, alpha=0.8, label="True Drift" if tp == true_drift_points[0] else "_")
        
        # Plot detected drift points
        marker_y_offset = 0
        y_min, y_max = ax.get_ylim()
        for det_name, det_points in detections.items():
            color = DETECTOR_COLORS.get(det_name, "#FFFFFF")
            for i, dp in enumerate(det_points):
                ax.axvline(x=dp, color=color, linestyle=':', linewidth=1.5, alpha=0.7,
                          label=f"{det_name}" if i == 0 else "_")
        
        ax.set_xlabel("Timestep", fontsize=12, fontweight='bold')
        ax.set_ylabel("Value", fontsize=12, fontweight='bold')
        ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
        ax.legend(loc='upper left', fontsize=9, facecolor=COLORS["background"], 
                 edgecolor=COLORS["grid"], labelcolor=COLORS["text"])
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor=COLORS["background"])
        
        return fig
    
    @staticmethod
    def plot_detector_internals(
        detector_name: str,
        metrics: Dict[str, List[float]],
        drift_points: List[int],
        true_drift_points: Optional[List[int]] = None,
        figsize: Tuple[int, int] = (14, 8),
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """
        Plot the internal metrics of a single detector over time.
        
        Args:
            detector_name: Name of the detector.
            metrics: Dict of metric_name → list_of_values.
            drift_points: Detected drift timesteps.
            true_drift_points: True drift timesteps.
            figsize: Figure dimensions.
            save_path: Optional save path.
        
        Returns:
            matplotlib Figure.
        """
        n_metrics = len(metrics)
        fig, axes = plt.subplots(n_metrics, 1, figsize=figsize, sharex=True)
        _apply_dark_style(fig, axes if n_metrics > 1 else np.array([axes]))
        
        if n_metrics == 1:
            axes = [axes]
        
        color = DETECTOR_COLORS.get(detector_name, "#4ECDC4")
        
        for ax, (metric_name, values) in zip(axes, metrics.items()):
            timesteps = np.arange(len(values))
            ax.plot(timesteps, values, color=color, linewidth=1.5, alpha=0.9, label=metric_name)
            
            # Mark drift points
            for dp in drift_points:
                if dp < len(values):
                    ax.axvline(x=dp, color=COLORS["drift_point"], linestyle=':', alpha=0.5)
            
            if true_drift_points:
                for tp in true_drift_points:
                    ax.axvline(x=tp, color=COLORS["warning_point"], linestyle='--', 
                              alpha=0.6, linewidth=1.5)
            
            ax.set_ylabel(metric_name.replace('_', ' ').title(), fontsize=10, fontweight='bold')
            ax.legend(fontsize=9, facecolor=COLORS["background"], 
                     edgecolor=COLORS["grid"], labelcolor=COLORS["text"])
        
        axes[-1].set_xlabel("Timestep", fontsize=12, fontweight='bold')
        fig.suptitle(f"{detector_name} — Internal Metrics", 
                    fontsize=14, fontweight='bold', color=COLORS["text"], y=1.01)
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor=COLORS["background"])
        
        return fig
    
    @staticmethod
    def plot_benchmark_comparison(
        results: List[Dict[str, Any]],
        metric: str = "f1_score",
        figsize: Tuple[int, int] = (12, 6),
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """
        Create a grouped bar chart comparing detectors across drift types.
        
        Args:
            results: List of EvaluationResult.to_dict() outputs.
            metric: Which metric to compare ('f1_score', 'detection_delay', etc.).
            figsize: Figure size.
            save_path: Optional save path.
        
        Returns:
            matplotlib Figure.
        """
        fig, ax = plt.subplots(figsize=figsize)
        _apply_dark_style(fig, ax)
        
        # Extract unique detectors and drift types
        detectors = sorted(set(r["Detector"] for r in results))
        drift_types = sorted(set(r["Drift Type"] for r in results))
        
        x = np.arange(len(drift_types))
        width = 0.8 / max(len(detectors), 1)
        
        for i, det in enumerate(detectors):
            values = []
            for dt in drift_types:
                match = [r for r in results if r["Detector"] == det and r["Drift Type"] == dt]
                if match:
                    val = float(match[0].get(metric, match[0].get("F1 Score", "0")))
                    values.append(val)
                else:
                    values.append(0.0)
            
            color = DETECTOR_COLORS.get(det, f"C{i}")
            bars = ax.bar(x + i * width - 0.4 + width / 2, values, width * 0.9,
                         label=det, color=color, alpha=0.85, edgecolor='white', linewidth=0.5)
            
            # Value labels on bars
            for bar, val in zip(bars, values):
                if val > 0:
                    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                           f'{val:.2f}', ha='center', va='bottom', fontsize=7,
                           color=COLORS["text"], fontweight='bold')
        
        metric_label = metric.replace('_', ' ').title()
        ax.set_xlabel("Drift Type", fontsize=12, fontweight='bold')
        ax.set_ylabel(metric_label, fontsize=12, fontweight='bold')
        ax.set_title(f"Detector Comparison — {metric_label}", fontsize=14, fontweight='bold', pad=15)
        ax.set_xticks(x)
        ax.set_xticklabels([dt.title() for dt in drift_types], fontsize=10)
        ax.legend(fontsize=9, facecolor=COLORS["background"], 
                 edgecolor=COLORS["grid"], labelcolor=COLORS["text"])
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor=COLORS["background"])
        
        return fig
    
    @staticmethod
    def plot_delay_heatmap(
        results: List[Dict[str, Any]],
        figsize: Tuple[int, int] = (10, 6),
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """
        Create a heatmap of detection delays across detectors and drift types.
        
        Args:
            results: List of EvaluationResult.to_dict() outputs.
            figsize: Figure size.
            save_path: Optional save path.
        
        Returns:
            matplotlib Figure.
        """
        fig, ax = plt.subplots(figsize=figsize)
        _apply_dark_style(fig, ax)
        
        detectors = sorted(set(r["Detector"] for r in results))
        drift_types = sorted(set(r["Drift Type"] for r in results))
        
        matrix = np.zeros((len(detectors), len(drift_types)))
        
        for i, det in enumerate(detectors):
            for j, dt in enumerate(drift_types):
                match = [r for r in results if r["Detector"] == det and r["Drift Type"] == dt]
                if match:
                    delay_str = match[0].get("Detection Delay", "inf")
                    try:
                        matrix[i, j] = float(delay_str)
                    except (ValueError, TypeError):
                        matrix[i, j] = float('nan')
        
        # Replace inf with NaN for display
        matrix = np.where(np.isinf(matrix), np.nan, matrix)
        
        im = ax.imshow(matrix, cmap='RdYlGn_r', aspect='auto', interpolation='nearest')
        
        ax.set_xticks(np.arange(len(drift_types)))
        ax.set_yticks(np.arange(len(detectors)))
        ax.set_xticklabels([dt.title() for dt in drift_types], fontsize=10)
        ax.set_yticklabels(detectors, fontsize=10)
        
        # Annotate cells
        for i in range(len(detectors)):
            for j in range(len(drift_types)):
                val = matrix[i, j]
                text = f"{val:.0f}" if not np.isnan(val) else "N/A"
                ax.text(j, i, text, ha="center", va="center", 
                       color="white", fontsize=11, fontweight='bold')
        
        ax.set_title("Detection Delay Heatmap (timesteps)", fontsize=14, 
                     fontweight='bold', pad=15)
        
        cbar = plt.colorbar(im, ax=ax, shrink=0.8)
        cbar.ax.tick_params(colors=COLORS["text"])
        cbar.set_label("Delay (timesteps)", color=COLORS["text"], fontsize=10)
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor=COLORS["background"])
        
        return fig
