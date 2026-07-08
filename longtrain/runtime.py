from __future__ import annotations

import json
import math
import os
import shutil
from contextlib import contextmanager
from pathlib import Path

import torch


def strip_net_prefix(state: dict) -> dict:
    if "state_dict" in state:
        state = state["state_dict"]
    return {
        key[len("net."):] if key.startswith("net.") else key: value
        for key, value in state.items()
    }


def load_torch(path: str | Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)


def mirage_key(key: str) -> str:
    if key.startswith("net."):
        key = key[len("net."):]
    for prefix in (
        "latent.",
        "decoder_level3.",
        "decoder_level2.",
        "decoder_level1.",
    ):
        if key.startswith(prefix):
            parts = key.split(".")
            key = ".".join(parts[:2] + ["core"] + parts[2:])
            break
    replacements = {
        ".attn.gatedcnn.": ".attn.local.",
        ".attn.mlp.": ".attn.stat_mlp.",
        ".attn.alpha_att": ".attn.alpha_global",
        ".attn.alpha_gated": ".attn.alpha_local",
        ".attn.alpha_mlp": ".attn.alpha_stat",
    }
    for source, target in replacements.items():
        key = key.replace(source, target)
    return key


def graft_mirage(model, checkpoint_path: str | Path) -> dict:
    source = strip_net_prefix(load_torch(checkpoint_path))
    target = model.state_dict()
    loaded = {}
    incompatible = []
    missing = []
    parameters = 0
    for source_key, value in source.items():
        target_key = mirage_key(source_key)
        if target_key not in target:
            missing.append((source_key, target_key))
        elif tuple(target[target_key].shape) != tuple(value.shape):
            incompatible.append(
                {
                    "source": source_key,
                    "target": target_key,
                    "source_shape": list(value.shape),
                    "target_shape": list(target[target_key].shape),
                }
            )
        else:
            loaded[target_key] = value
            parameters += value.numel()
    target.update(loaded)
    model.load_state_dict(target, strict=True)
    report = {
        "loaded_tensors": len(loaded),
        "loaded_parameters": parameters,
        "shape_incompatible": incompatible,
        "source_only": missing,
        "target_keys": sorted(loaded),
    }
    if len(loaded) != 947 or parameters != 6324655 or len(incompatible) != 36:
        raise RuntimeError(
            "unexpected MIRAGE graft coverage: "
            f"{len(loaded)} tensors, {parameters} params, "
            f"{len(incompatible)} incompatible"
        )
    return report


def load_prefixed(module, checkpoint_path: str | Path, prefixes: tuple[str, ...]):
    checkpoint = load_torch(checkpoint_path)
    state = checkpoint.get("model", checkpoint.get("state_dict", checkpoint))
    cleaned = {}
    for key, value in state.items():
        for prefix in prefixes:
            if key.startswith(prefix):
                cleaned[key[len(prefix):]] = value
                break
        else:
            if not any("." in prefix for prefix in prefixes):
                cleaned[key] = value
    missing, unexpected = module.load_state_dict(cleaned, strict=False)
    return missing, unexpected


class ModelEMA:
    def __init__(self, model, decay: float, names: set[str] | None = None):
        self.decay = decay
        self.names = names or {
            name for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }
        parameters = dict(model.named_parameters())
        self.shadow = {
            name: parameters[name].detach().clone()
            for name in self.names
        }

    @torch.no_grad()
    def update(self, model):
        parameters = dict(model.named_parameters())
        for name, shadow in self.shadow.items():
            shadow.lerp_(parameters[name].detach(), 1.0 - self.decay)

    def state_dict(self):
        return {
            "decay": self.decay,
            "names": sorted(self.names),
            "shadow": {key: value.detach().cpu() for key, value in self.shadow.items()},
        }

    def load_state_dict(self, state, model):
        self.decay = float(state["decay"])
        self.names = set(state["names"])
        parameters = dict(model.named_parameters())
        self.shadow = {
            key: value.to(parameters[key].device, dtype=parameters[key].dtype)
            for key, value in state["shadow"].items()
        }

    @contextmanager
    def apply(self, model):
        parameters = dict(model.named_parameters())
        backup = {
            name: parameters[name].detach().clone()
            for name in self.shadow
        }
        try:
            with torch.no_grad():
                for name, value in self.shadow.items():
                    parameters[name].copy_(value)
            yield
        finally:
            with torch.no_grad():
                for name, value in backup.items():
                    parameters[name].copy_(value)


class StageSchedule:
    def __init__(self, stage_config: dict):
        self.config = stage_config["schedule"]
        self.multiplier = 1.0

    def state_dict(self):
        return {"multiplier": self.multiplier}

    def load_state_dict(self, state):
        self.multiplier = float(state.get("multiplier", 1.0))

    def halve(self):
        self.multiplier = max(0.25, self.multiplier * 0.5)

    @staticmethod
    def _linear(start, end, position, length):
        if length <= 1:
            return end
        return start + (end - start) * min(1.0, position / (length - 1))

    @staticmethod
    def _cosine(start, end, position, length):
        if length <= 1:
            return end
        ratio = min(1.0, position / (length - 1))
        return end + 0.5 * (start - end) * (1.0 + math.cos(math.pi * ratio))

    def value(self, group: str, step: int) -> float:
        settings = self.config["groups"][group]
        kind = self.config["kind"]
        if kind == "c1_bridge":
            if step < 5000:
                value = settings["bridge"]
            elif step < 7000:
                value = self._linear(
                    settings["bridge"], settings["transition_end"], step - 5000, 2000
                )
            else:
                value = self._cosine(
                    settings["transition_end"],
                    settings["end"],
                    step - 7000,
                    93000,
                )
        elif kind == "c2_soft_restart":
            ramp = int(self.config["ramp"])
            if step < ramp:
                value = self._linear(
                    settings["start"], settings["peak"], step, ramp
                )
            else:
                value = self._cosine(
                    settings["peak"],
                    settings["end"],
                    step - ramp,
                    int(self.config["cosine"]),
                )
        else:
            warmup = int(self.config["warmup"])
            cosine = int(self.config["cosine"])
            if step < warmup:
                value = self._linear(
                    settings["start"], settings["peak"], step, warmup
                )
            elif step < warmup + cosine:
                value = self._cosine(
                    settings["peak"],
                    settings["end"],
                    step - warmup,
                    cosine,
                )
            else:
                value = settings["end"]
        return float(value) * self.multiplier

    def apply(self, optimizer, step: int):
        for group in optimizer.param_groups:
            group["lr"] = self.value(group["lr_key"], step)


def no_weight_decay(name: str, parameter: torch.Tensor) -> bool:
    lowered = name.lower()
    return (
        parameter.ndim <= 1
        or name.endswith(".bias")
        or "norm" in lowered
        or "temperature" in lowered
        or "logit" in lowered
    )


def make_parameter_groups(
    named_groups: dict[str, list[tuple[str, torch.nn.Parameter]]],
    weight_decay: float,
):
    groups = []
    seen = set()
    for lr_key, named_parameters in named_groups.items():
        decay = []
        no_decay = []
        for name, parameter in named_parameters:
            if not parameter.requires_grad or id(parameter) in seen:
                continue
            seen.add(id(parameter))
            (no_decay if no_weight_decay(name, parameter) else decay).append(parameter)
        if decay:
            groups.append(
                {
                    "params": decay,
                    "lr": 0.0,
                    "weight_decay": weight_decay,
                    "lr_key": lr_key,
                    "group_name": f"{lr_key}.decay",
                }
            )
        if no_decay:
            groups.append(
                {
                    "params": no_decay,
                    "lr": 0.0,
                    "weight_decay": 0.0,
                    "lr_key": lr_key,
                    "group_name": f"{lr_key}.no_decay",
                }
            )
    return groups


def atomic_torch_save(value: dict, path: str | Path, min_free_gb: float):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(path.parent).free / 1024**3
    if free < min_free_gb:
        raise RuntimeError(
            f"refusing checkpoint write: only {free:.1f} GB free below "
            f"{min_free_gb:.1f} GB guard"
        )
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def append_jsonl(path: str | Path, value: dict):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, sort_keys=True) + "\n")
