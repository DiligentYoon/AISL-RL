from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch


from collections.abc import Callable
from dataclasses import MISSING
from typing import Literal

import torch

# ==================
# Internal helpers.
# ==================

def _ensure_tensor(value, data: torch.Tensor) -> torch.Tensor:
    """Convert scalar/list/tensor to a tensor matching data's dtype and device."""
    if not isinstance(value, torch.Tensor):
        return torch.as_tensor(value, dtype=data.dtype, device=data.device)
    if value.device != data.device:
        return value.to(device=data.device)
    return value


# ==================
# Noise as functions.
# ==================

def constant_noise(data: torch.Tensor, bias: float, operation: str = "add") -> torch.Tensor:
    """Applies a constant noise bias to a given data set.

    Args:
        data: The unmodified data set to apply noise to.
        bias: Constant bias value. Can be a scalar, list, or tensor.
              If a list or tensor of length == data.shape[-1], bias is applied per-dimension.
        operation: One of "add", "scale", or "abs".

    Returns:
        The data modified by the noise parameters provided.
    """
    bias = _ensure_tensor(bias, data)

    if operation == "add":
        return data + bias
    elif operation == "scale":
        return data * bias
    elif operation == "abs":
        return torch.zeros_like(data) + bias
    else:
        raise ValueError(f"Unknown operation in noise: {operation}")


def uniform_noise(data: torch.Tensor, min: float, max: float, operation: str = "add") -> torch.Tensor:
    """Applies a uniform noise to a given data set.

    Args:
        data: The unmodified data set to apply noise to.
        min: Lower bound of the uniform distribution. Can be a scalar, list, or tensor.
               If a list or tensor of length == data.shape[-1], applied per-dimension.
        max: Upper bound of the uniform distribution. Can be a scalar, list, or tensor.
               If a list or tensor of length == data.shape[-1], applied per-dimension.
        operation: One of "add", "scale", or "abs".

    Returns:
        The data modified by the noise parameters provided.
    """
    min = _ensure_tensor(min, data)
    max = _ensure_tensor(max, data)

    if operation == "add":
        return data + torch.rand_like(data) * (max - min) + min
    elif operation == "scale":
        return data * (torch.rand_like(data) * (max - min) + min)
    elif operation == "abs":
        return torch.rand_like(data) * (max - min) + min
    else:
        raise ValueError(f"Unknown operation in noise: {operation}")


def gaussian_noise(data: torch.Tensor, mean: float, std: float, operation: str = "add") -> torch.Tensor:
    """Applies a gaussian noise to a given data set.

    Args:
        data: The unmodified data set to apply noise to.
        mean: Mean of the gaussian distribution. Can be a scalar, list, or tensor.
              If a list or tensor of length == data.shape[-1], applied per-dimension.
        std: Standard deviation of the gaussian distribution. Can be a scalar, list, or tensor.
             If a list or tensor of length == data.shape[-1], applied per-dimension.
             Set individual elements to 0.0 to suppress noise for specific observation axes.
        operation: One of "add", "scale", or "abs".

    Returns:
        The data modified by the noise parameters provided.
    """
    mean = _ensure_tensor(mean, data)
    std = _ensure_tensor(std, data)

    if operation == "add":
        return data + mean + std * torch.randn_like(data)
    elif operation == "scale":
        return data * (mean + std * torch.randn_like(data))
    elif operation == "abs":
        return mean + std * torch.randn_like(data)
    else:
        raise ValueError(f"Unknown operation in noise: {operation}")


##
# Config-time helpers.
##

def build_noise_std_vector(groups: dict) -> list:
    """Expand per-group noise std into a flat list matching observation dimension.

    Converts a human-readable group definition into a flat per-dimension std list
    that can be passed directly to gaussian_noise (or any noise function) as the
    ``std`` parameter. The order of groups must match the observation tensor's
    concat order in ``_get_observations()``.

    Args:
        groups: dict of {"group_name": {"dim": int, "std": float}, ...}.
                Keys are used only for readability; insertion order is preserved (Python 3.7+).
                Set "std" to 0.0 for axes that should receive no noise (e.g., internal values).

    Returns:
        Flat list of std values with length == sum of all "dim" values.

    Example::

        groups = {
            "base_lin_vel": {"dim": 3, "std": 0.05},
            "command":      {"dim": 3, "std": 0.0},
        }
        build_noise_std_vector(groups)
        # → [0.05, 0.05, 0.05, 0.0, 0.0, 0.0]
    """
    std_vector = []
    for name, spec in groups.items():
        std_vector.extend([spec["std"]] * spec["dim"])
    return std_vector


def build_noise_uniform_vector(groups: dict) -> list:
    n_min = []
    n_max = []

    for group in groups.values():
        dim = group["dim"]
        low = group["min"]
        high = group["max"]

        n_min.extend([low] * dim)
        n_max.extend([high] * dim)

    return n_min, n_max


def build_multi_agent_noise_uniform_vector(shared_groups: dict, agent_groups: dict, operation: str="add") -> dict:
    """Build indexed noise layouts for multi-agent observations."""

    layouts = {}

    for agent, groups in agent_groups.items():
        layout = []
        start = 0

        for name, spec in groups.items():
            is_shared = spec is None

            if is_shared:
                spec = shared_groups[name]

            dim = spec["dim"]
            end = start + dim

            layout.append({
                "indices": slice(start, end),
                "shared_key": name if is_shared else None,
                "params": {
                    key: value
                    for key, value in spec.items()
                    if key != "dim"
                },
            })

            start = end

        layouts[agent] = {
            "groups": layout,
            "dim": start,
        }

    return {
        "layouts": layouts,
        "operation": operation,
    }


def apply_observation_noise(data: torch.Tensor | dict[str, torch.Tensor], noise_type: str, **noise_params) -> torch.Tensor | dict[str, torch.Tensor]:
    """Apply noise to single- or multi-agent observations."""

    noise_functions = {
        "uniform": uniform_noise,
        "gaussian": gaussian_noise,
        "constant": constant_noise,
    }

    if noise_type not in noise_functions:
        raise RuntimeError(f"Unknown observation noise type: {noise_type}")

    noise_fn = noise_functions[noise_type]

    # Single-Agent
    if isinstance(data, torch.Tensor):
        return noise_fn(data, **noise_params)

    # Multi-Agent
    layouts = noise_params["layouts"]
    operation = noise_params.get("operation", "add")

    shared_noise = {}
    noisy_data = {}

    for agent, obs in data.items():
        layout = layouts[agent]

        if obs.shape[-1] != layout["dim"]:
            raise ValueError(
                f"{agent}: Observation dimension mismatch. "
                f"Expected {layout['dim']}, got {obs.shape[-1]}"
            )

        noisy_obs = obs.clone()

        for group in layout["groups"]:
            indices = group["indices"]
            shared_key = group["shared_key"]
            params = group["params"]

            obs_group = obs[..., indices]

            # Agent-specific noise
            if shared_key is None:
                noisy_obs[..., indices] = noise_fn(obs_group, **params, operation=operation)
                continue

            # Sample shared noise only once
            if shared_key not in shared_noise:
                shared_noise[shared_key] = noise_fn(obs_group, **params, operation="abs")

            noise = shared_noise[shared_key]

            # Apply shared noise
            if operation == "add":
                noisy_obs[..., indices] = obs_group + noise
            elif operation == "scale":
                noisy_obs[..., indices] = obs_group * noise
            elif operation == "abs":
                noisy_obs[..., indices] = noise
            else:
                raise ValueError(f"Unknown operation: {operation}")

        noisy_data[agent] = noisy_obs

    return noisy_data