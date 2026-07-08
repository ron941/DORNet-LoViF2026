"""Paper-level naming wrapper for the strongest MA-DORC V4 model.

The implementation is intentionally kept weight-compatible with the original
experiment checkpoint names.  Use the classes exported here for new clean
experiments instead of importing the historical experiment files directly.
"""

from net.rcfnet_dorc_small import DegradationSemanticExtractor as DSEDyn
from net.rcfnet_ma_dorc_small import WeightOnlyWaveSkipBlock as WaveSkipCalibrator
from net.rcfnet_ma_dorc_v2_small import MIRAGECoreBlockV2 as MIRAGECoreBlock
from net.rcfnet_ma_dorc_v4_small import (
    ADECResidualV4 as ADECResidualCorrector,
    ConvDINOContentPrior as CSADINOContentPrior,
    DEGRADATION_NAMES,
    MIRAGEADECBlockV4 as MIRAGEADECBlock,
    RCFNetMADORCV4,
    WindowSemanticFeatureVerifier as SemanticFeatureVerifier,
)


class DORCNet(RCFNetMADORCV4):
    """DORCNet-V4: DSE-controlled ADEC with CSA-ConvDINO verification."""


RCFNet = DORCNet
MIRAGE = DORCNet
