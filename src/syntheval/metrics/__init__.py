"""Built-in metrics. Importing this package registers them."""
from .base import EvalContext, Metric, MetricResult, PILLARS
from . import fidelity, utility, privacy, rare, detection  # noqa: F401

__all__ = ["EvalContext", "Metric", "MetricResult", "PILLARS"]
