from transformers import AutoConfig, AutoModel

from .configuration import ThetaConfig
from .lape import LAPEStore
from .modeling import ThetaModel
from .pipeline_weight_space import (
    DecodedModel,
    EncodedModel,
    WeightSpacePipeline,
)
from .refinement import (
    calibrate_layer_rms,
    clamp_bn_running_var,
    refine_latents,
)

AutoConfig.register(ThetaConfig.model_type, ThetaConfig)
AutoModel.register(ThetaConfig, ThetaModel)

__all__ = [
    "DecodedModel",
    "EncodedModel",
    "LAPEStore",
    "ThetaConfig",
    "ThetaModel",
    "WeightSpacePipeline",
    "calibrate_layer_rms",
    "clamp_bn_running_var",
    "refine_latents",
]
