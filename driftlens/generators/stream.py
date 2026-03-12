"""
Synthetic Data Stream Generator with Configurable Drift Injection.

This module generates synthetic data streams where the underlying distribution
can change over time according to different drift patterns. These streams
are used to benchmark and evaluate concept drift detection algorithms
under controlled conditions.

Supported drift types:
    - sudden:      Abrupt change at a specific timestep
    - gradual:     Smooth linear transition over a window
    - incremental: Slow, continuous parameter shift
    - recurring:   Periodic oscillation between two distributions

Reference:
    Lu, J., Liu, A., Dong, F., Gu, F., Gama, J., & Zhang, G. (2018).
    Learning under concept drift: A review.
    IEEE Transactions on Knowledge and Data Engineering, 31(12), 2346-2363.
"""

import numpy as np
from typing import Tuple, Optional, Dict, Any, List
from dataclasses import dataclass, field


@dataclass
class DriftConfig:
    """Configuration for a drift event in the data stream."""
    
    drift_type: str = "sudden"           # sudden, gradual, incremental, recurring
    drift_position: int = 500            # Timestep where drift begins
    drift_width: int = 100               # Width of transition (for gradual/incremental)
    
    # Pre-drift distribution parameters (Gaussian)
    mean_before: float = 0.0
    std_before: float = 1.0
    
    # Post-drift distribution parameters
    mean_after: float = 3.0
    std_after: float = 1.0
    
    # Recurring drift parameters
    recurrence_period: int = 300         # Period of oscillation for recurring drift
    
    def __post_init__(self):
        valid_types = {"sudden", "gradual", "incremental", "recurring"}
        if self.drift_type not in valid_types:
            raise ValueError(f"Invalid drift_type: {self.drift_type}. Must be one of {valid_types}")


class DriftStream:
    """
    Synthetic data stream generator with controlled concept drift.
    
    Generates a 1D data stream from Gaussian distributions with configurable
    drift injection. The drift_map attribute records the true drift status
    at each timestep for evaluation purposes.
    
    Args:
        length: Total number of observations to generate.
        config: DriftConfig specifying the drift parameters.
        seed: Random seed for reproducibility.
    
    Example:
        >>> config = DriftConfig(drift_type="sudden", drift_position=500,
        ...                      mean_before=0.0, mean_after=3.0)
        >>> stream = DriftStream(length=1000, config=config, seed=42)
        >>> data, labels = stream.generate()
        >>> print(f"Stream length: {len(data)}, Drift at: {stream.true_drift_points}")
    """
    
    def __init__(
        self,
        length: int = 1000,
        config: Optional[DriftConfig] = None,
        seed: int = 42,
    ):
        self.length = length
        self.config = config or DriftConfig()
        self.seed = seed
        self._rng = np.random.RandomState(seed)
        
        self.data: Optional[np.ndarray] = None
        self.drift_labels: Optional[np.ndarray] = None  # True drift indicator per timestep
        self.true_drift_points: List[int] = []
    
    def _mixing_weight(self, t: int) -> float:
        """
        Calculate the mixing weight between pre-drift and post-drift distributions.
        
        Returns:
            w: float in [0, 1]. 0 = fully pre-drift, 1 = fully post-drift.
        """
        cfg = self.config
        
        if cfg.drift_type == "sudden":
            return 0.0 if t < cfg.drift_position else 1.0
        
        elif cfg.drift_type == "gradual":
            if t < cfg.drift_position:
                return 0.0
            elif t >= cfg.drift_position + cfg.drift_width:
                return 1.0
            else:
                # Linear probability ramp: increasing chance of sampling from new dist
                progress = (t - cfg.drift_position) / cfg.drift_width
                return progress
        
        elif cfg.drift_type == "incremental":
            if t < cfg.drift_position:
                return 0.0
            elif t >= cfg.drift_position + cfg.drift_width:
                return 1.0
            else:
                # Sigmoid-like smooth transition
                progress = (t - cfg.drift_position) / cfg.drift_width
                return 1.0 / (1.0 + np.exp(-10 * (progress - 0.5)))
        
        elif cfg.drift_type == "recurring":
            if t < cfg.drift_position:
                return 0.0
            else:
                # Sinusoidal oscillation between distributions
                phase = (t - cfg.drift_position) / cfg.recurrence_period
                return 0.5 * (1.0 + np.sin(2 * np.pi * phase))
        
        return 0.0
    
    def generate(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate the complete data stream.
        
        Returns:
            data: Array of shape (length,) with the generated observations.
            drift_labels: Binary array where 1 indicates a timestep in a drifted region.
        """
        cfg = self.config
        data = np.zeros(self.length)
        drift_labels = np.zeros(self.length, dtype=int)
        
        for t in range(self.length):
            w = self._mixing_weight(t)
            
            # Interpolate distribution parameters
            mean_t = (1 - w) * cfg.mean_before + w * cfg.mean_after
            std_t = (1 - w) * cfg.std_before + w * cfg.std_after
            
            # For gradual drift, we sample from one of the two distributions
            # based on the mixing weight as a probability
            if cfg.drift_type == "gradual" and 0 < w < 1:
                if self._rng.random() < w:
                    data[t] = self._rng.normal(cfg.mean_after, cfg.std_after)
                else:
                    data[t] = self._rng.normal(cfg.mean_before, cfg.std_before)
            else:
                data[t] = self._rng.normal(mean_t, std_t)
            
            # Label drift regions
            if w > 0.1:  # Threshold for "in drift"
                drift_labels[t] = 1
        
        self.data = data
        self.drift_labels = drift_labels
        
        # Identify true drift points (transitions from 0 → 1)
        self.true_drift_points = []
        for t in range(1, self.length):
            if drift_labels[t] == 1 and drift_labels[t - 1] == 0:
                self.true_drift_points.append(t)
        
        # For sudden drift, the drift point is exact
        if cfg.drift_type == "sudden":
            self.true_drift_points = [cfg.drift_position]
        
        return data, drift_labels
    
    def generate_error_stream(
        self,
        base_error_rate: float = 0.1,
        drift_error_rate: float = 0.4,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate a binary error stream (for error-rate-based detectors like DDM).
        
        Simulates a classifier whose error rate changes when drift occurs.
        
        Args:
            base_error_rate: Error rate in the stable regime (default: 0.1).
            drift_error_rate: Error rate after drift (default: 0.4).
        
        Returns:
            errors: Binary array where 1 = error, 0 = correct.
            drift_labels: Binary array marking drift regions.
        """
        cfg = self.config
        errors = np.zeros(self.length, dtype=int)
        drift_labels = np.zeros(self.length, dtype=int)
        
        for t in range(self.length):
            w = self._mixing_weight(t)
            error_rate = (1 - w) * base_error_rate + w * drift_error_rate
            errors[t] = 1 if self._rng.random() < error_rate else 0
            
            if w > 0.1:
                drift_labels[t] = 1
        
        self.drift_labels = drift_labels
        
        # Identify true drift points
        self.true_drift_points = []
        for t in range(1, self.length):
            if drift_labels[t] == 1 and drift_labels[t - 1] == 0:
                self.true_drift_points.append(t)
        if cfg.drift_type == "sudden":
            self.true_drift_points = [cfg.drift_position]
        
        return errors, drift_labels
    
    def get_info(self) -> Dict[str, Any]:
        """Return a summary of the stream configuration."""
        return {
            "length": self.length,
            "drift_type": self.config.drift_type,
            "drift_position": self.config.drift_position,
            "drift_width": self.config.drift_width,
            "mean_before": self.config.mean_before,
            "mean_after": self.config.mean_after,
            "std_before": self.config.std_before,
            "std_after": self.config.std_after,
            "true_drift_points": self.true_drift_points,
            "seed": self.seed,
        }
