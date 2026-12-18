"""Built-in generators. Importing this package registers them; optional dependencies load lazily."""
from .base import Generator
from . import gaussian_copula, privbayes, ctgan_family, dp_sgd, dp_gan, great, tabcascade, diffltm  # noqa: F401

__all__ = ["Generator"]
