"""
DriftLens Benchmark Runner.

Runs all drift detection algorithms across all drift types and generates
a comprehensive results table. Results are saved to CSV for reproducibility.

Usage:
    python -m experiments.run_benchmark
"""

import sys
import os
import csv
import time
import numpy as np
from datetime import datetime
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from driftlens.detectors import DDM, ADWIN, PageHinkley, StatisticalDetector
from driftlens.generators.stream import DriftStream, DriftConfig
from driftlens.evaluation.metrics import DriftEvaluator

# ─────────────────────────────────────────────────────────────────────────────
# Benchmark Configuration
# ─────────────────────────────────────────────────────────────────────────────

STREAM_LENGTH = 1000
SEED = 42
NUM_RUNS = 5  # Average over multiple seeds for robustness

DRIFT_CONFIGS = {
    "sudden": DriftConfig(
        drift_type="sudden",
        drift_position=500,
        mean_before=0.0, std_before=1.0,
        mean_after=3.0, std_after=1.0,
    ),
    "gradual": DriftConfig(
        drift_type="gradual",
        drift_position=400,
        drift_width=200,
        mean_before=0.0, std_before=1.0,
        mean_after=3.0, std_after=1.0,
    ),
    "incremental": DriftConfig(
        drift_type="incremental",
        drift_position=400,
        drift_width=200,
        mean_before=0.0, std_before=1.0,
        mean_after=3.0, std_after=1.0,
    ),
    "recurring": DriftConfig(
        drift_type="recurring",
        drift_position=300,
        mean_before=0.0, std_before=1.0,
        mean_after=3.0, std_after=1.0,
        recurrence_period=200,
    ),
}

DETECTORS = {
    "DDM": lambda: DDM(min_num_instances=30, warning_level=2.0, drift_level=3.0),
    "ADWIN": lambda: ADWIN(delta=0.002, min_window_length=10),
    "Page-Hinkley": lambda: PageHinkley(threshold=50.0, delta_ph=0.005),
    "Statistical (JS)": lambda: StatisticalDetector(method="js", threshold=0.1),
    "Statistical (KL)": lambda: StatisticalDetector(method="kl", threshold=0.15),
    "Statistical (PSI)": lambda: StatisticalDetector(method="psi", threshold=0.2),
}


def run_detector_on_stream(detector, data, error_data, det_name):
    """Run a detector on a data stream and return detected drift points."""
    # DDM needs binary error stream; others use raw data
    stream_to_use = error_data if det_name == "DDM" else data
    
    for val in stream_to_use:
        detector.update(float(val))
    
    return detector.state.drift_points


def print_table(headers, rows, col_widths=None):
    """Print a formatted ASCII table."""
    if col_widths is None:
        col_widths = [max(len(str(h)), max(len(str(r[i])) for r in rows)) + 2 
                      for i, h in enumerate(headers)]
    
    # Header
    header_str = "│".join(f" {h:<{w-1}}" for h, w in zip(headers, col_widths))
    sep = "┼".join("─" * w for w in col_widths)
    
    print(f"\n{'─' * sum(col_widths)}")
    print(header_str)
    print(sep)
    
    # Rows
    for row in rows:
        row_str = "│".join(f" {str(v):<{w-1}}" for v, w in zip(row, col_widths))
        print(row_str)
    
    print(f"{'─' * sum(col_widths)}\n")


def main():
    """Run the full benchmark."""
    print("\n" + "═" * 70)
    print("  🔬 DriftLens — Concept Drift Detection Benchmark")
    print("═" * 70)
    print(f"\n  Stream Length:    {STREAM_LENGTH}")
    print(f"  Number of Runs:  {NUM_RUNS}")
    print(f"  Drift Types:     {', '.join(DRIFT_CONFIGS.keys())}")
    print(f"  Detectors:       {', '.join(DETECTORS.keys())}")
    print(f"  Timestamp:       {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    evaluator = DriftEvaluator(tolerance=50)
    all_results = []
    
    for drift_name, drift_config in DRIFT_CONFIGS.items():
        print(f"\n{'─' * 50}")
        print(f"  🌊 Drift Type: {drift_name.upper()}")
        print(f"{'─' * 50}")
        
        for det_name, det_factory in DETECTORS.items():
            avg_metrics = {
                "delay": [], "fpr": [], "precision": [], "recall": [], "f1": []
            }
            
            for run in range(NUM_RUNS):
                run_seed = SEED + run * 17
                
                # Generate data
                stream = DriftStream(
                    length=STREAM_LENGTH, config=drift_config, seed=run_seed
                )
                data, drift_labels = stream.generate()
                error_data, _ = stream.generate_error_stream(
                    base_error_rate=0.1, drift_error_rate=0.4
                )
                
                # Run detector
                det = det_factory()
                detected = run_detector_on_stream(det, data, error_data, det_name)
                
                # Evaluate
                result = evaluator.evaluate(
                    true_drift_points=stream.true_drift_points,
                    detected_drift_points=detected,
                    stream_length=STREAM_LENGTH,
                    detector_name=det_name,
                    drift_type=drift_name,
                )
                
                avg_metrics["delay"].append(result.detection_delay)
                avg_metrics["fpr"].append(result.false_positive_rate)
                avg_metrics["precision"].append(result.precision)
                avg_metrics["recall"].append(result.recall)
                avg_metrics["f1"].append(result.f1_score)
            
            # Average across runs
            avg_result = {
                "Detector": det_name,
                "Drift Type": drift_name,
                "Detection Delay": f"{np.mean(avg_metrics['delay']):.1f}",
                "FPR": f"{np.mean(avg_metrics['fpr']):.4f}",
                "Precision": f"{np.mean(avg_metrics['precision']):.4f}",
                "Recall": f"{np.mean(avg_metrics['recall']):.4f}",
                "F1 Score": f"{np.mean(avg_metrics['f1']):.4f}",
            }
            
            all_results.append(avg_result)
            
            status_icon = "✅" if float(avg_result["F1 Score"]) > 0.5 else "⚠️"
            print(f"  {status_icon} {det_name:<22} | F1={avg_result['F1 Score']} | "
                  f"Delay={avg_result['Detection Delay']} | "
                  f"Precision={avg_result['Precision']} | Recall={avg_result['Recall']}")
    
    # ─── Print Summary Table ───
    print("\n\n" + "═" * 70)
    print("  📊 BENCHMARK RESULTS SUMMARY")
    print("═" * 70)
    
    headers = ["Detector", "Drift Type", "Delay", "FPR", "Prec", "Recall", "F1"]
    rows = [
        [r["Detector"], r["Drift Type"], r["Detection Delay"], 
         r["FPR"], r["Precision"], r["Recall"], r["F1 Score"]]
        for r in all_results
    ]
    print_table(headers, rows)
    
    # ─── Save CSV ───
    output_dir = Path(__file__).resolve().parent
    csv_path = output_dir / "benchmark_results.csv"
    
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=all_results[0].keys())
        writer.writeheader()
        writer.writerows(all_results)
    
    print(f"  💾 Results saved to: {csv_path}")
    print(f"\n{'═' * 70}")
    print("  ✨ Benchmark complete!")
    print(f"{'═' * 70}\n")
    
    return all_results


if __name__ == "__main__":
    main()
