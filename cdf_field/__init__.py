"""Our own configuration-space distance field (neural CDF) for DIVAS.

The DIVAS pipeline depends only on the ``CDFField`` contract in ``field.py``.
``AnalyticStubField`` is a runnable stand-in; ``NeuralCDFField`` + ``model.py`` /
``data_gen.py`` / ``train.py`` are the real implementation (step A).
"""
from cdf_field.field import AnalyticStubField, CDFField, NeuralCDFField

__all__ = ["AnalyticStubField", "CDFField", "NeuralCDFField"]
