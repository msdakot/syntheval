"""syntheval: an open-source harness for auditing synthetic tabular data."""
from .benchmark import Benchmark, BenchmarkResult, GeneratorSpec, RunResult
from .data import Splits, load_table, make_splits
from .datasets import make_transactions
from .generators.base import Generator
from .metadata import Metadata, SliceSpec, infer_metadata
from .metrics.base import EvalContext, Metric, MetricResult
from .privacy import PrivacySpec
from .registry import generators, get_generator, get_metric, metrics, register_generator, register_metric

__version__ = "0.1.0"

__all__ = [
    "Benchmark", "BenchmarkResult", "GeneratorSpec", "RunResult", "Splits", "load_table", "make_splits",
    "make_transactions", "Generator", "Metadata", "SliceSpec", "infer_metadata", "EvalContext", "Metric",
    "MetricResult", "PrivacySpec", "generators", "metrics", "get_generator", "get_metric",
    "register_generator", "register_metric",
]
