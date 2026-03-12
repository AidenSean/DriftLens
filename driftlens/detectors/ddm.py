"""
Drift Detection Method (DDM).

The DDM monitors the error rate of a classification model. It assumes that 
the error rate will decrease (or stay stable) if the model is performing 
correctly on the current data distribution. When the error rate increases 
beyond learned statistical bounds, drift is detected.

The algorithm tracks:
    - p_i: the error rate at timestep i
    - s_i: the standard deviation of the error rate, sqrt(p_i * (1 - p_i) / i)

Warning level:  p_i + s_i >= p_min + warning_level * s_min
Drift level:    p_i + s_i >= p_min + drift_level * s_min

Reference:
    Gama, J., Medas, P., Castillo, G., & Rodrigues, P. (2004).
    Learning with drift detection. In Advances in Artificial Intelligence (SBIA 2004).
    Lecture Notes in Computer Science, vol 3171. Springer.
"""

import math
from typing import Dict, Any

from driftlens.detectors.base import DriftDetector, DriftState


class DDM(DriftDetector):
    """
    Drift Detection Method (DDM) — Gama et al. (2004).
    
    Monitors the online error rate of a learner and triggers warnings
    and drift alarms based on statistical process control bounds.
    
    Args:
        min_num_instances: Minimum number of instances before detection starts.
        warning_level: Number of standard deviations for the warning threshold (default: 2.0).
        drift_level: Number of standard deviations for the drift threshold (default: 3.0).
    
    Example:
        >>> detector = DDM(warning_level=2.0, drift_level=3.0)
        >>> errors = [0]*200 + [1,0]*100  # stable, then noisy
        >>> for e in errors:
        ...     state = detector.update(e)
        ...     if state.has_drift:
        ...         print(f"Drift at {state.current_index}")
    """
    
    def __init__(
        self,
        min_num_instances: int = 30,
        warning_level: float = 2.0,
        drift_level: float = 3.0,
    ):
        super().__init__(name="DDM")
        self.min_num_instances = min_num_instances
        self.warning_level = warning_level
        self.drift_level = drift_level
        
        # Internal state
        self._n: int = 0                # Total samples seen
        self._p: float = 0.0            # Current error rate
        self._s: float = 0.0            # Current standard deviation
        self._p_min: float = float('inf')  # Minimum observed p + s
        self._s_min: float = float('inf')  # s at minimum p + s
        self._sum_errors: float = 0.0   # Running sum of errors
    
    def update(self, value: float) -> DriftState:
        """
        Process an error indicator (0 = correct, 1 = error).
        
        Args:
            value: Binary error indicator or continuous error value in [0, 1].
        
        Returns:
            Updated DriftState.
        """
        self._n += 1
        self._state.current_index = self._n
        
        # Update running error rate
        self._sum_errors += value
        self._p = self._sum_errors / self._n
        self._s = math.sqrt(self._p * (1.0 - self._p) / self._n) if self._p < 1.0 else 0.0
        
        # Record metrics for visualization
        self._record_metric("error_rate", self._p)
        self._record_metric("std_dev", self._s)
        self._record_metric("p_plus_s", self._p + self._s)
        
        # Skip detection for the initial burn-in period
        if self._n < self.min_num_instances:
            self._state.status = DriftState.IN_CONTROL
            self._record_metric("threshold_warning", 0)
            self._record_metric("threshold_drift", 0)
            return self._state
        
        # Update minimum statistics
        if self._p + self._s < self._p_min + self._s_min:
            self._p_min = self._p
            self._s_min = self._s
        
        # Calculate thresholds
        warning_threshold = self._p_min + self.warning_level * self._s_min
        drift_threshold = self._p_min + self.drift_level * self._s_min
        
        self._record_metric("threshold_warning", warning_threshold)
        self._record_metric("threshold_drift", drift_threshold)
        
        # Check drift/warning conditions
        current_val = self._p + self._s
        
        if current_val >= drift_threshold:
            self._state.status = DriftState.DRIFT
            self._state.drift_points.append(self._n)
        elif current_val >= warning_threshold:
            self._state.status = DriftState.WARNING
            self._state.warning_points.append(self._n)
        else:
            self._state.status = DriftState.IN_CONTROL
        
        return self._state
    
    def reset(self) -> None:
        """Reset DDM to its initial clean state."""
        self._n = 0
        self._p = 0.0
        self._s = 0.0
        self._p_min = float('inf')
        self._s_min = float('inf')
        self._sum_errors = 0.0
        self._state = DriftState()
        self._internal_metrics = {}
    
    def get_params(self) -> Dict[str, Any]:
        return {
            "min_num_instances": self.min_num_instances,
            "warning_level": self.warning_level,
            "drift_level": self.drift_level,
        }
