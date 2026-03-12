"""
Page-Hinkley Test — Sequential Change-Point Detection.

The Page-Hinkley test is a sequential analysis technique for monitoring
changes in the mean of a Gaussian signal. It computes the cumulative
sum of the differences between observed values and the running mean,
and triggers an alarm when this cumulative sum exceeds a threshold.

The test statistic is:
    U_T = sum_{t=1}^{T} (x_t - x_bar_T - delta)
    m_T = min_{t=1..T} U_t
    PH_T = U_T - m_T

Drift is detected when PH_T > lambda (threshold).

Reference:
    Page, E. S. (1954). Continuous inspection schemes.
    Biometrika, 41(1/2), 100-115.
    
    Hinkley, D. V. (1971). Inference about the change-point from cumulative sum tests.
    Biometrika, 58(3), 509-523.
"""

import math
from typing import Dict, Any

from driftlens.detectors.base import DriftDetector, DriftState


class PageHinkley(DriftDetector):
    """
    Page-Hinkley Test for concept drift detection.
    
    Monitors the cumulative sum of deviations from the running mean.
    When the cumulative sum exceeds a threshold, drift is signaled.
    
    Args:
        min_num_instances: Minimum observations before detection (default: 30).
        delta_ph: Magnitude threshold — the minimum change in mean to detect 
                  (default: 0.005). Acts as a tolerance for small fluctuations.
        threshold: Lambda parameter — detection threshold for the PH statistic 
                   (default: 50.0). Lower → more sensitive, higher → fewer false positives.
        alpha: Forgetting factor for the running mean (default: 1.0 - 0.0001).
               Set < 1 to give more weight to recent observations.
    
    Example:
        >>> detector = PageHinkley(threshold=50.0)
        >>> import numpy as np
        >>> stream = np.concatenate([np.random.normal(0, 0.1, 300),
        ...                          np.random.normal(1, 0.1, 300)])
        >>> for val in stream:
        ...     state = detector.update(val)
        ...     if state.has_drift:
        ...         print(f"Drift at {state.current_index}")
    """
    
    def __init__(
        self,
        min_num_instances: int = 30,
        delta_ph: float = 0.005,
        threshold: float = 50.0,
        alpha: float = 0.9999,
    ):
        super().__init__(name="Page-Hinkley")
        self.min_num_instances = min_num_instances
        self.delta_ph = delta_ph
        self.threshold = threshold
        self.alpha = alpha
        
        # Internal state
        self._n: int = 0
        self._running_mean: float = 0.0
        self._sum: float = 0.0           # Cumulative sum U_T
        self._min_sum: float = float('inf')  # Minimum observed U_t
    
    def update(self, value: float) -> DriftState:
        """
        Process a new observation.
        
        Args:
            value: A real-valued observation from the data stream.
        
        Returns:
            Updated DriftState.
        """
        self._n += 1
        self._state.current_index = self._n
        
        # Update running mean with optional forgetting factor
        if self._n == 1:
            self._running_mean = value
        else:
            self._running_mean = self.alpha * self._running_mean + (1 - self.alpha) * value
            # Also track overall mean for the cumulative sum
            old_mean = self._running_mean
            self._running_mean = old_mean + (value - old_mean) / self._n
        
        # Update cumulative sum: U_T = sum(x_t - x_bar - delta)
        self._sum += (value - self._running_mean - self.delta_ph)
        
        # Track minimum cumulative sum
        if self._sum < self._min_sum:
            self._min_sum = self._sum
        
        # Page-Hinkley statistic
        ph_stat = self._sum - self._min_sum
        
        # Record metrics for visualization
        self._record_metric("cumulative_sum", self._sum)
        self._record_metric("min_cumulative_sum", self._min_sum)
        self._record_metric("ph_statistic", ph_stat)
        self._record_metric("running_mean", self._running_mean)
        
        # Skip detection in burn-in period
        if self._n < self.min_num_instances:
            self._state.status = DriftState.IN_CONTROL
            return self._state
        
        # Check threshold
        if ph_stat > self.threshold:
            self._state.status = DriftState.DRIFT
            self._state.drift_points.append(self._n)
        elif ph_stat > self.threshold * 0.7:  # Warning at 70% of threshold
            self._state.status = DriftState.WARNING
            self._state.warning_points.append(self._n)
        else:
            self._state.status = DriftState.IN_CONTROL
        
        return self._state
    
    def reset(self) -> None:
        """Reset Page-Hinkley to initial state."""
        self._n = 0
        self._running_mean = 0.0
        self._sum = 0.0
        self._min_sum = float('inf')
        self._state = DriftState()
        self._internal_metrics = {}
    
    def get_params(self) -> Dict[str, Any]:
        return {
            "min_num_instances": self.min_num_instances,
            "delta_ph": self.delta_ph,
            "threshold": self.threshold,
            "alpha": self.alpha,
        }
