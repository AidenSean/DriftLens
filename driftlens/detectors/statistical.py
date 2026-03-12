"""
Statistical Distribution Comparison Detectors.

This module implements distribution-based drift detection using classical
statistical divergence measures. These methods compare the distribution
of a reference window against a sliding test window.

Implemented measures:
    - KL Divergence (Kullback-Leibler)
    - JS Divergence (Jensen-Shannon) — symmetric, bounded version of KL
    - PSI (Population Stability Index) — widely used in credit scoring / fintech

Reference:
    Kullback, S., & Leibler, R. A. (1951). On Information and Sufficiency.
    The Annals of Mathematical Statistics, 22(1), 79-86.
    
    Lin, J. (1991). Divergence measures based on the Shannon entropy.
    IEEE Transactions on Information Theory, 37(1), 145-151.
"""

import math
import numpy as np
from typing import Dict, Any, Optional, List

from driftlens.detectors.base import DriftDetector, DriftState


class StatisticalDetector(DriftDetector):
    """
    Distribution-based drift detector using KL, JS divergence, or PSI.
    
    Compares a fixed reference window distribution against a sliding
    test window using histogram-based distribution estimation.
    
    Args:
        method: Divergence measure to use. One of 'kl', 'js', 'psi' (default: 'js').
        reference_window_size: Size of the reference (baseline) window (default: 200).
        test_window_size: Size of the sliding test window (default: 100).
        threshold: Divergence value above which drift is declared (default: 0.1).
        warning_threshold: Divergence value for warning level (default: 0.05).
        n_bins: Number of bins for histogram estimation (default: 20).
        epsilon: Small constant to avoid log(0) (default: 1e-10).
    
    Example:
        >>> detector = StatisticalDetector(method='js', threshold=0.1)
        >>> import numpy as np
        >>> stream = np.concatenate([np.random.normal(0, 1, 500),
        ...                          np.random.normal(2, 1.5, 500)])
        >>> for val in stream:
        ...     state = detector.update(val)
        ...     if state.has_drift:
        ...         print(f"Drift at {state.current_index}")
    """
    
    METHODS = {'kl', 'js', 'psi'}
    
    def __init__(
        self,
        method: str = "js",
        reference_window_size: int = 200,
        test_window_size: int = 100,
        threshold: float = 0.1,
        warning_threshold: float = 0.05,
        n_bins: int = 20,
        epsilon: float = 1e-10,
    ):
        method = method.lower()
        if method not in self.METHODS:
            raise ValueError(f"Unknown method: {method}. Choose from {self.METHODS}")
        
        super().__init__(name=f"Statistical ({method.upper()})")
        self.method = method
        self.reference_window_size = reference_window_size
        self.test_window_size = test_window_size
        self.threshold = threshold
        self.warning_threshold = warning_threshold
        self.n_bins = n_bins
        self.epsilon = epsilon
        
        # Data buffers
        self._all_data: List[float] = []
        self._n: int = 0
        self._reference_set: bool = False
        self._reference_data: Optional[np.ndarray] = None
    
    def _to_distribution(self, data: np.ndarray, bin_edges: np.ndarray) -> np.ndarray:
        """Convert raw data to a probability distribution via histogram."""
        hist, _ = np.histogram(data, bins=bin_edges)
        hist = hist.astype(float)
        hist += self.epsilon  # Avoid zeros
        return hist / hist.sum()
    
    def _kl_divergence(self, p: np.ndarray, q: np.ndarray) -> float:
        """KL(P || Q) = sum(P * log(P / Q))"""
        return float(np.sum(p * np.log(p / q)))
    
    def _js_divergence(self, p: np.ndarray, q: np.ndarray) -> float:
        """JS(P || Q) = 0.5 * KL(P || M) + 0.5 * KL(Q || M), where M = 0.5*(P+Q)"""
        m = 0.5 * (p + q)
        return 0.5 * self._kl_divergence(p, m) + 0.5 * self._kl_divergence(q, m)
    
    def _psi(self, p: np.ndarray, q: np.ndarray) -> float:
        """PSI = sum((P - Q) * ln(P / Q))"""
        return float(np.sum((p - q) * np.log(p / q)))
    
    def _compute_divergence(self, ref_data: np.ndarray, test_data: np.ndarray) -> float:
        """Compute the selected divergence measure between two datasets."""
        # Create common bin edges from the combined data range
        combined = np.concatenate([ref_data, test_data])
        bin_edges = np.linspace(combined.min() - 1e-5, combined.max() + 1e-5, self.n_bins + 1)
        
        p = self._to_distribution(ref_data, bin_edges)
        q = self._to_distribution(test_data, bin_edges)
        
        if self.method == 'kl':
            return self._kl_divergence(p, q)
        elif self.method == 'js':
            return self._js_divergence(p, q)
        elif self.method == 'psi':
            return self._psi(p, q)
        else:
            raise ValueError(f"Unknown method: {self.method}")
    
    def update(self, value: float) -> DriftState:
        """
        Process a new observation.
        
        The first `reference_window_size` observations form the reference 
        distribution. After that, a sliding test window is compared against 
        the reference using the selected divergence measure.
        
        Args:
            value: A real-valued observation from the data stream.
        
        Returns:
            Updated DriftState.
        """
        self._n += 1
        self._state.current_index = self._n
        self._all_data.append(value)
        
        # Building reference window
        if self._n <= self.reference_window_size:
            self._record_metric("divergence", 0.0)
            self._record_metric("threshold", self.threshold)
            self._state.status = DriftState.IN_CONTROL
            
            # Lock in reference once we have enough data
            if self._n == self.reference_window_size:
                self._reference_data = np.array(self._all_data[:self.reference_window_size])
                self._reference_set = True
            
            return self._state
        
        # Not enough data for test window yet
        if self._n < self.reference_window_size + self.test_window_size:
            self._record_metric("divergence", 0.0)
            self._record_metric("threshold", self.threshold)
            self._state.status = DriftState.IN_CONTROL
            return self._state
        
        # Compute divergence between reference and current test window
        test_data = np.array(self._all_data[-self.test_window_size:])
        divergence = self._compute_divergence(self._reference_data, test_data)
        
        self._record_metric("divergence", divergence)
        self._record_metric("threshold", self.threshold)
        
        # Check thresholds
        if divergence >= self.threshold:
            self._state.status = DriftState.DRIFT
            self._state.drift_points.append(self._n)
        elif divergence >= self.warning_threshold:
            self._state.status = DriftState.WARNING
            self._state.warning_points.append(self._n)
        else:
            self._state.status = DriftState.IN_CONTROL
        
        return self._state
    
    def reset(self) -> None:
        """Reset detector to initial state."""
        self._all_data = []
        self._n = 0
        self._reference_set = False
        self._reference_data = None
        self._state = DriftState()
        self._internal_metrics = {}
    
    def get_params(self) -> Dict[str, Any]:
        return {
            "method": self.method,
            "reference_window_size": self.reference_window_size,
            "test_window_size": self.test_window_size,
            "threshold": self.threshold,
            "warning_threshold": self.warning_threshold,
            "n_bins": self.n_bins,
        }
