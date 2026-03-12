"""
Abstract base class for all concept drift detectors.

All drift detection algorithms in DriftLens inherit from DriftDetector,
providing a consistent interface for streaming data analysis.

References:
    Gama, J., et al. (2014). A survey on concept drift adaptation.
    ACM Computing Surveys, 46(4), 1-37.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any


@dataclass
class DriftState:
    """Encapsulates the current state of a drift detector."""
    
    IN_CONTROL = "in_control"
    WARNING = "warning"
    DRIFT = "drift"
    
    status: str = "in_control"
    drift_points: List[int] = field(default_factory=list)
    warning_points: List[int] = field(default_factory=list)
    current_index: int = 0
    
    @property
    def has_drift(self) -> bool:
        return self.status == self.DRIFT
    
    @property
    def has_warning(self) -> bool:
        return self.status == self.WARNING


class DriftDetector(ABC):
    """
    Abstract base class for concept drift detection algorithms.
    
    All detectors process data one observation at a time via the `update()`
    method and expose their internal state through a `DriftState` object.
    
    Subclasses must implement:
        - update(value): Process a new observation and update internal state.
        - reset(): Reset the detector to its initial state.
        - get_params(): Return a dictionary of the detector's hyperparameters.
    
    Usage:
        detector = SomeDetector(threshold=3.0)
        for t, value in enumerate(data_stream):
            detector.update(value)
            if detector.state.has_drift:
                print(f"Drift detected at timestep {t}")
                detector.reset()
    """
    
    def __init__(self, name: str = "DriftDetector"):
        self._name = name
        self._state = DriftState()
        self._internal_metrics: Dict[str, List[float]] = {}
    
    @property
    def name(self) -> str:
        """Human-readable name of the detector."""
        return self._name
    
    @property
    def state(self) -> DriftState:
        """Current drift detection state."""
        return self._state
    
    @property
    def internal_metrics(self) -> Dict[str, List[float]]:
        """
        Dictionary of internal metric histories for visualization.
        
        Keys are metric names (e.g., 'error_rate', 'window_size'),
        values are lists of metric values recorded at each timestep.
        """
        return self._internal_metrics
    
    @abstractmethod
    def update(self, value: float) -> DriftState:
        """
        Process a new observation.
        
        Args:
            value: The new observation (typically an error indicator: 
                   0 for correct prediction, 1 for error, or a continuous value).
        
        Returns:
            Updated DriftState reflecting the current detection status.
        """
        pass
    
    @abstractmethod
    def reset(self) -> None:
        """Reset the detector to its initial state, clearing all history."""
        pass
    
    @abstractmethod
    def get_params(self) -> Dict[str, Any]:
        """Return a dictionary of the detector's configuration parameters."""
        pass
    
    def _record_metric(self, name: str, value: float) -> None:
        """Record an internal metric value for later visualization."""
        if name not in self._internal_metrics:
            self._internal_metrics[name] = []
        self._internal_metrics[name].append(value)
    
    def __repr__(self) -> str:
        params = ", ".join(f"{k}={v}" for k, v in self.get_params().items())
        return f"{self.__class__.__name__}({params})"
