"""
Evaluation Metrics for Concept Drift Detection.

Provides standardized metrics for assessing the performance of drift 
detection algorithms, including detection delay, false positive rate,
missed detection rate, and F1 score for drift events.

Reference:
    Bifet, A., Holmes, G., Kirkby, R., & Pfahringer, B. (2010).
    MOA: Massive online analysis. Journal of Machine Learning Research, 11, 1601-1604.
"""

import numpy as np
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field


@dataclass
class EvaluationResult:
    """Container for drift detection evaluation results."""
    
    detector_name: str = ""
    drift_type: str = ""
    
    # Core metrics
    detection_delay: float = float('inf')    # Average timesteps between true and detected drift
    false_positive_rate: float = 0.0          # Fraction of false alarms in stable regions
    missed_detection_rate: float = 0.0        # Fraction of true drifts not detected
    precision: float = 0.0                    # TP / (TP + FP)
    recall: float = 0.0                       # TP / (TP + FN)
    f1_score: float = 0.0                     # 2 * P * R / (P + R)
    
    # Raw counts
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    total_detections: int = 0
    total_true_drifts: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for tabular display."""
        return {
            "Detector": self.detector_name,
            "Drift Type": self.drift_type,
            "Detection Delay": f"{self.detection_delay:.1f}",
            "FPR": f"{self.false_positive_rate:.4f}",
            "Missed Rate": f"{self.missed_detection_rate:.4f}",
            "Precision": f"{self.precision:.4f}",
            "Recall": f"{self.recall:.4f}",
            "F1 Score": f"{self.f1_score:.4f}",
        }


class DriftEvaluator:
    """
    Evaluates drift detection performance against ground truth.
    
    Given the true drift points and the detected drift points, computes
    a comprehensive set of evaluation metrics.
    
    Args:
        tolerance: Maximum distance (in timesteps) between a detected drift 
                   and a true drift for it to count as a true positive (default: 50).
        stable_margin: Number of timesteps around each true drift point that 
                       are excluded from false positive calculation (default: 100).
    
    Example:
        >>> evaluator = DriftEvaluator(tolerance=50)
        >>> result = evaluator.evaluate(
        ...     true_drift_points=[500],
        ...     detected_drift_points=[510, 520, 800],
        ...     stream_length=1000,
        ...     detector_name="DDM",
        ...     drift_type="sudden"
        ... )
        >>> print(f"F1: {result.f1_score:.3f}, Delay: {result.detection_delay:.0f}")
    """
    
    def __init__(
        self,
        tolerance: int = 50,
        stable_margin: int = 100,
    ):
        self.tolerance = tolerance
        self.stable_margin = stable_margin
    
    def evaluate(
        self,
        true_drift_points: List[int],
        detected_drift_points: List[int],
        stream_length: int,
        detector_name: str = "",
        drift_type: str = "",
    ) -> EvaluationResult:
        """
        Evaluate detection performance.
        
        Args:
            true_drift_points: List of timesteps where true drift occurred.
            detected_drift_points: List of timesteps where the detector flagged drift.
            stream_length: Total length of the data stream.
            detector_name: Name of the detector (for reporting).
            drift_type: Type of drift (for reporting).
        
        Returns:
            EvaluationResult with all metrics computed.
        """
        result = EvaluationResult(
            detector_name=detector_name,
            drift_type=drift_type,
            total_true_drifts=len(true_drift_points),
            total_detections=len(detected_drift_points),
        )
        
        if not true_drift_points and not detected_drift_points:
            result.precision = 1.0
            result.recall = 1.0
            result.f1_score = 1.0
            result.detection_delay = 0.0
            return result
        
        if not true_drift_points:
            # No true drifts — all detections are false positives
            result.false_positives = len(detected_drift_points)
            result.false_positive_rate = 1.0 if detected_drift_points else 0.0
            result.precision = 0.0
            result.recall = 1.0  # No drifts to miss
            result.f1_score = 0.0
            return result
        
        if not detected_drift_points:
            # No detections — all true drifts are missed
            result.false_negatives = len(true_drift_points)
            result.missed_detection_rate = 1.0
            result.precision = 1.0  # No false positives
            result.recall = 0.0
            result.f1_score = 0.0
            return result
        
        # Match detected drifts to true drifts
        matched_true = set()
        matched_detected = set()
        delays = []
        
        # Sort detected points
        sorted_detected = sorted(detected_drift_points)
        
        for true_point in true_drift_points:
            # Find the first detected point within tolerance AFTER the true drift
            best_match = None
            best_delay = float('inf')
            
            for i, det_point in enumerate(sorted_detected):
                if i in matched_detected:
                    continue
                
                delay = det_point - true_point
                
                # Only consider detections that come after the true drift point
                # (within tolerance window)
                if -self.tolerance // 4 <= delay <= self.tolerance:
                    if abs(delay) < abs(best_delay):
                        best_delay = delay
                        best_match = i
            
            if best_match is not None:
                matched_true.add(true_point)
                matched_detected.add(best_match)
                delays.append(max(0, best_delay))  # Delay is positive
        
        # Compute metrics
        result.true_positives = len(matched_true)
        result.false_negatives = len(true_drift_points) - result.true_positives
        result.false_positives = len(detected_drift_points) - result.true_positives
        
        # Detection delay (average delay for matched drifts)
        result.detection_delay = np.mean(delays) if delays else float('inf')
        
        # False positive rate: FP / (FP + TN)
        # Approximate TN as timesteps not near any true drift
        drift_zone_size = sum(
            min(self.stable_margin, stream_length - tp) for tp in true_drift_points
        )
        stable_region_size = max(stream_length - drift_zone_size, 1)
        result.false_positive_rate = result.false_positives / stable_region_size
        
        # Missed detection rate
        result.missed_detection_rate = (
            result.false_negatives / len(true_drift_points) if true_drift_points else 0
        )
        
        # Precision & Recall
        if result.true_positives + result.false_positives > 0:
            result.precision = result.true_positives / (result.true_positives + result.false_positives)
        else:
            result.precision = 0.0
        
        if result.true_positives + result.false_negatives > 0:
            result.recall = result.true_positives / (result.true_positives + result.false_negatives)
        else:
            result.recall = 0.0
        
        # F1 Score
        if result.precision + result.recall > 0:
            result.f1_score = 2 * result.precision * result.recall / (result.precision + result.recall)
        else:
            result.f1_score = 0.0
        
        return result
