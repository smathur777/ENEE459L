from __future__ import annotations

from typing import Any, Mapping, Sequence

from lab06.quantize import precision_row, select_calibration
from lab06.tensors import TensorError


def sweep_precisions(
    model: Mapping[str, Any],
    configs: Sequence[Mapping[str, Any]],
) -> tuple[dict, ...]:
    """Benchmark each configuration against the original model in input order."""
    activations = tuple(model.get("activations") or ())
    if not activations:
        raise TensorError("No INT8 build can be calibrated without activation samples.")

    model_name = model["name"]
    tensors = list(model["tensors"])
    all_values = tuple(value for sample in activations for value in sample.data)
    rows: list[dict] = []
    seen_labels: set[str] = set()

    for config in configs:
        label = str(config.get("label") or config.get("precision") or "")
        if label in seen_labels:
            raise TensorError(f"Duplicate configuration label {label!r}.")
        seen_labels.add(label)

        policy = str(config.get("calibration", "all"))
        calibration_values = select_calibration(activations, policy=policy)
        row = precision_row(
            model_name=model_name,
            config={**config, "label": label},
            tensors=tensors,
            calibration_values=calibration_values,
            all_values=all_values,
        )
        rows.append(row)

    if not rows:
        raise TensorError("A precision sweep requires at least one configuration.")
    return tuple(rows)
