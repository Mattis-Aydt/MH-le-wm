"""Per-level model loading for the hierarchical planner."""

from __future__ import annotations

from typing import Any


def load_level_model(default_model: Any, spec: dict | None, g: int, device):
    """Resolve one level's model.

    ``model: null`` reuses the eval policy model. A checkpoint path is loaded
    with the level stride, moved to the solver device, and frozen for planning.
    """
    spec = spec or {}
    path = spec.get('model')
    if path is None:
        return default_model

    import stable_worldmodel as swm

    model = swm.wm.utils.load_pretrained(
        path, extra_args={'steps_per_chunk': g}
    )
    model.steps_per_chunk = g
    model = model.to(device).eval()
    model.requires_grad_(False)
    model.interpolate_pos_encoding = True
    return model


def path_tag(spec: str | None) -> str:
    """Compact checkpoint label used in diagnostics."""
    if spec is None:
        return 'eval-model'
    parts = str(spec).replace('\\', '/').split('/')
    return '/'.join(parts[-2:])
