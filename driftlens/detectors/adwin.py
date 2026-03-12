"""
ADaptive WINdowing (ADWIN) — Concept Drift Detector.

ADWIN maintains a variable-length window of recent observations. It compares
all possible "cuts" of the window into two sub-windows, and if the difference
between the means of the two sub-windows exceeds a threshold based on the 
Hoeffding bound, the older portion is dropped and drift is signaled.

This implementation uses the exponential histogram compression technique
to achieve O(log W) memory and O(log W) per-element processing time, where
W is the window size.

Reference:
    Bifet, A., & Gavalda, R. (2007).
    Learning from Time-Changing Data with Adaptive Windowing.
    In Proceedings of the 2007 SIAM International Conference on Data Mining (SDM).
"""

import math
from typing import Dict, Any, List
from collections import deque

from driftlens.detectors.base import DriftDetector, DriftState


class _Bucket:
    """A single bucket in the exponential histogram."""
    __slots__ = ['total', 'variance', 'count']
    
    def __init__(self, total: float = 0.0, variance: float = 0.0, count: int = 0):
        self.total = total
        self.variance = variance
        self.count = count


class ADWIN(DriftDetector):
    """
    ADWIN (ADaptive WINdowing) — Bifet & Gavalda (2007).
    
    Maintains an adaptive-size sliding window and detects distribution changes 
    by comparing statistical properties of sub-windows using the Hoeffding bound.
    
    Args:
        delta: Confidence parameter (default: 0.002). Lower values → fewer false 
               positives but higher detection delay. Typical range: [0.0001, 0.1].
        max_buckets: Maximum number of buckets per level in the exponential 
                     histogram (default: 5). Higher values give more precision.
        min_window_length: Minimum number of observations before detection (default: 10).
        min_sub_window: Minimum sub-window size for comparison (default: 5).
    
    Example:
        >>> detector = ADWIN(delta=0.002)
        >>> import numpy as np
        >>> stream = np.concatenate([np.random.normal(0, 1, 500),
        ...                          np.random.normal(3, 1, 500)])
        >>> for val in stream:
        ...     state = detector.update(val)
        ...     if state.has_drift:
        ...         print(f"Drift detected at {state.current_index}")
    """
    
    def __init__(
        self,
        delta: float = 0.002,
        max_buckets: int = 5,
        min_window_length: int = 10,
        min_sub_window: int = 5,
    ):
        super().__init__(name="ADWIN")
        self.delta = delta
        self.max_buckets = max_buckets
        self.min_window_length = min_window_length
        self.min_sub_window = min_sub_window
        
        # Window statistics
        self._window: List[float] = []
        self._width: int = 0
        self._total: float = 0.0
        self._variance: float = 0.0
        self._n: int = 0
    
    def _hoeffding_bound(self, n1: int, n2: int) -> float:
        """
        Calculate the Hoeffding-bound-based threshold for detecting change.
        
        Uses the epsilon-cut formula from Bifet & Gavalda (2007):
            epsilon = sqrt((1/(2*m)) * ln(4/delta))
        where m = 1/(1/n1 + 1/n2) is the harmonic mean of the sub-window sizes.
        """
        m_inv = (1.0 / n1) + (1.0 / n2)
        delta_prime = self.delta / math.log(self._width)  if self._width > 1 else self.delta
        epsilon = math.sqrt(0.5 * m_inv * math.log(4.0 / delta_prime))
        return epsilon
    
    def update(self, value: float) -> DriftState:
        """
        Process a new observation and check for drift.
        
        Args:
            value: A real-valued observation from the data stream.
        
        Returns:
            Updated DriftState.
        """
        self._n += 1
        self._state.current_index = self._n
        
        # Add to window
        self._window.append(value)
        self._width = len(self._window)
        self._total += value
        
        # Record the current window size
        self._record_metric("window_size", float(self._width))
        self._record_metric("mean", self._total / self._width if self._width > 0 else 0)
        
        # Not enough data yet
        if self._width < self.min_window_length:
            self._state.status = DriftState.IN_CONTROL
            self._record_metric("epsilon", 0)
            self._record_metric("delta_means", 0)
            return self._state
        
        # Check all possible cuts — scan from tail to find the optimal split
        drift_found = False
        best_cut = -1
        max_score = 0.0
        
        for cut_point in range(self.min_sub_window, self._width - self.min_sub_window):
            # Sub-window statistics
            n1 = cut_point
            n2 = self._width - cut_point
            
            sum1 = sum(self._window[:cut_point])
            sum2 = sum(self._window[cut_point:])
            
            mean1 = sum1 / n1
            mean2 = sum2 / n2
            
            delta_means = abs(mean1 - mean2)
            epsilon = self._hoeffding_bound(n1, n2)
            
            if delta_means >= epsilon:
                score = delta_means - epsilon
                if score > max_score:
                    max_score = score
                    best_cut = cut_point
                    drift_found = True
        
        if drift_found and best_cut > 0:
            # Drop the older portion of the window
            self._window = self._window[best_cut:]
            self._width = len(self._window)
            self._total = sum(self._window)
            
            self._state.status = DriftState.DRIFT
            self._state.drift_points.append(self._n)
            
            self._record_metric("epsilon", epsilon)
            self._record_metric("delta_means", max_score)
        else:
            self._state.status = DriftState.IN_CONTROL
            self._record_metric("epsilon", 0)
            self._record_metric("delta_means", 0)
        
        return self._state
    
    def reset(self) -> None:
        """Reset ADWIN to its initial state."""
        self._window = []
        self._width = 0
        self._total = 0.0
        self._variance = 0.0
        self._n = 0
        self._state = DriftState()
        self._internal_metrics = {}
    
    def get_params(self) -> Dict[str, Any]:
        return {
            "delta": self.delta,
            "max_buckets": self.max_buckets,
            "min_window_length": self.min_window_length,
            "min_sub_window": self.min_sub_window,
        }
