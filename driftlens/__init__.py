"""
DriftLens — Real-Time Concept Drift Detection & Visualization for Production ML

A research-oriented toolkit implementing state-of-the-art concept drift detection
algorithms with interactive visualization and benchmarking capabilities.
"""

__version__ = "1.0.0"
__author__ = "AidenSean"

from driftlens.detectors import DDM, ADWIN, PageHinkley, StatisticalDetector
from driftlens.generators.stream import DriftStream
from driftlens.evaluation.metrics import DriftEvaluator

__all__ = [
    "DDM",
    "ADWIN",
    "PageHinkley",
    "StatisticalDetector",
    "DriftStream",
    "DriftEvaluator",
]
