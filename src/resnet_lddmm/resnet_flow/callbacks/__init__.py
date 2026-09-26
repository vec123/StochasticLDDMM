"""Training callbacks for ResNetLDDMM, one module per concern.

    export        TrajectoryExporter, PoseShapeExporter
    diagnostics   DiagnosticsCallback
    encoder       EncoderGraphLogger
    gradients     NetworkStructureInspector, GradientLogger, RequiresGradMonitor
    pose          PoseLogger
    logs          VerboseCallback, LossLogger
"""

from src.resnet_lddmm.resnet_flow.callbacks.diagnostics import DiagnosticsCallback
from src.resnet_lddmm.resnet_flow.callbacks.encoder import EncoderGraphLogger
from src.resnet_lddmm.resnet_flow.callbacks.export import PoseShapeExporter, TrajectoryExporter
from src.resnet_lddmm.resnet_flow.callbacks.gradients import (
    GradientLogger, NetworkStructureInspector, RequiresGradMonitor,
)
from src.resnet_lddmm.resnet_flow.callbacks.logs import LossLogger, VerboseCallback
from src.resnet_lddmm.resnet_flow.callbacks.pose import PoseLogger

__all__ = [
    "DiagnosticsCallback", "EncoderGraphLogger", "GradientLogger", "LossLogger",
    "NetworkStructureInspector", "PoseLogger", "PoseShapeExporter", "RequiresGradMonitor",
    "TrajectoryExporter", "VerboseCallback",
]
