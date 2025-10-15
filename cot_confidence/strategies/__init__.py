"""
Strategy modules
"""

from .base import BaseStrategy
from .zero_shot import ZeroShot
from .few_shot import FewShotCoT
from .auto_reason import AutoReason

from .deepconf import DeepConf
from .baseline import Baseline

__all__ = [
    'BaseStrategy',
    'ZeroShot',
    'FewShotCoT',
    'AutoReason',
    'Baseline',
    'DeepConf'
]
