"""DIVAS augmentation pipeline: one demonstration -> many collision-aware demos.

Reuses the dt_algo flow + Jacobian engine (via ``generator.py``) and depends on
the CDF only through the ``cdf_field.CDFField`` seam.
"""
from divas_aug.augment import AugmentationResult, DivasAugmenter
from divas_aug.config import DivasConfig
from divas_aug.demo import Demonstration, DemoSource, SplineDemoSource, load_demo, save_dataset

__all__ = [
    "AugmentationResult",
    "Demonstration",
    "DemoSource",
    "DivasAugmenter",
    "DivasConfig",
    "SplineDemoSource",
    "load_demo",
    "save_dataset",
]
