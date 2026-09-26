"""Shape loading: config paths -> normalised shapes in one shared frame.

The frame is a pure function of the FILES, so loading again after a run
reproduces exactly the frame the weights were trained in -- which is what lets
apply put its output back into world coordinates without the checkpoint having
to carry the transform.
"""

import glob
import os

from src.resnet_lddmm.resnet_flow.config import CENTERING_DOMAINS
from src.resnet_lddmm.resnet_flow.io import joint_normalize, load_shape

# Cohort members are every file of these types in cfg.source, in this order.
SHAPE_EXTENSIONS = (".obj", ".ply", ".vtp", ".npy")


def normalization_domain(cfg):
    """cfg.centering -> the (min, max) domain joint_normalize places shapes in.

    getattr so a stub config without the field still builds.
    """
    return CENTERING_DOMAINS[getattr(cfg, "centering", "box")]


def spatial_dim(cfg):
    """cfg.dim, the spatial dimension; getattr so a stub config still builds (3D)."""
    return getattr(cfg, "dim", 3)


def load_pair(cfg):
    """cfg.source/cfg.target -> both shapes, normalised into ONE shared frame.

    The frame is a pure function of the two FILES, so calling this again after a
    run reproduces exactly the frame the weights were trained in. That is what
    lets apply put its output back into world coordinates without the checkpoint
    having to carry the transform.

    Args:
        cfg: ExperimentCfg with .source, .target and .centering

    Returns:
        (source_norm, target_norm, transform)
    """
    dim = spatial_dim(cfg)
    normalized, transform = joint_normalize(
        [load_shape(cfg.source, dim=dim), load_shape(cfg.target, dim=dim)],
        domain=normalization_domain(cfg),
    )
    return normalized[0], normalized[1], transform


def load_cohort(cfg):
    """cfg.source (a folder) and cfg.target -> the cohort and the template, normalised.

    Every shape file in cfg.source is a cohort member; cfg.target is the template.
    All of them are normalised TOGETHER, into one frame.

    Args:
        cfg: ExperimentCfg with .source, .target, .centering and .dim

    Returns:
        (cohort_norm list of Shape, template_norm Shape, transform)

    Raises:
        ValueError: cfg.source holds no shape file
    """
    cohort_paths = [p for ext in SHAPE_EXTENSIONS
                    for p in sorted(glob.glob(os.path.join(cfg.source, "*" + ext)))]
    if not cohort_paths:
        raise ValueError(f"No shape files found in {cfg.source} ({', '.join(SHAPE_EXTENSIONS)})")

    dim = spatial_dim(cfg)
    cohort_shapes = [load_shape(p, dim=dim) for p in cohort_paths]
    template_shape = load_shape(cfg.target, dim=dim)

    normalized, transform = joint_normalize(cohort_shapes + [template_shape],
                                           domain=normalization_domain(cfg))
    return normalized[:-1], normalized[-1], transform
