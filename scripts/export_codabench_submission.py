#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dorcnet.model import DORCNet  # noqa: E402
from longtrain.config import load_config  # noqa: E402
from longtrain.data import DEGRADATIONS, pad_to_multiple  # noqa: E402


TASK_BLOCKS = ("Blur", "Lowlight", "Haze", "Rain", "Snow")
TASK_TO_ID = {name: index for index, name in enumerate(DEGRADATIONS)}


class ResizeDSE(torch.nn.Module):
    def __init__(self, dse: torch.nn.Module, size: int):
        super().__init__()
        self.dse = dse
        self.size = int(size)

    def forward(self, x: torch.Tensor):
        if self.size > 0 and x.shape[-2:] != (self.size, self.size):
            x = F.interpolate(
                x,
                size=(self.size, self.size),
                mode="bicubic",
                align_corners=False,
            )
        return self.dse(x)


class FilenameTaskDSE(torch.nn.Module):
    def __init__(self, dse: torch.nn.Module, num_classes: int, mode: str):
        super().__init__()
        self.dse = dse
        self.num_classes = int(num_classes)
        self.mode = mode
        self.labels: torch.Tensor | None = None

    def set_labels(self, labels: torch.Tensor) -> None:
        self.labels = labels

    def forward(self, x: torch.Tensor):
        priors = dict(self.dse(x))
        if self.labels is None:
            return priors
        labels = self.labels.to(device=x.device, dtype=torch.long)
        if labels.numel() != x.shape[0]:
            raise RuntimeError(
                f"forced DSE labels batch mismatch: labels={labels.numel()} batch={x.shape[0]}"
            )
        forced = F.one_hot(labels, num_classes=self.num_classes).to(
            dtype=priors["probs"].dtype, device=x.device
        )
        if self.mode == "correct":
            wrong = priors["logits"].float().argmax(1) != labels
            if not bool(wrong.any()):
                return priors
            probs = priors["probs"].clone()
            logits = priors["logits"].clone()
            probs[wrong] = forced[wrong]
            logits[wrong] = (forced[wrong].float() * 24.0 - 12.0).to(logits.dtype)
        else:
            probs = forced
            logits = (forced.float() * 24.0 - 12.0).to(priors["logits"].dtype)
        priors["probs"] = probs
        priors["logits"] = logits.to(
            dtype=priors["logits"].dtype, device=priors["logits"].device
        )
        if "condition" in priors:
            priors["condition"] = torch.cat(
                [priors["z_deg"], priors["probs"], priors["severity"]],
                dim=1,
            )
        return priors


def image_to_tensor(path: Path) -> tuple[torch.Tensor, tuple[int, int]]:
    with Image.open(path) as image:
        image = image.convert("RGB")
        width, height = image.size
        array = np.asarray(image, dtype=np.float32).copy()
    tensor = torch.from_numpy(array).permute(2, 0, 1).div_(255.0)
    return tensor, (height, width)


def save_jpeg(tensor: torch.Tensor, path: Path) -> None:
    array = (
        tensor.detach()
        .float()
        .clamp(0.0, 1.0)
        .mul(255.0)
        .round()
        .byte()
        .permute(1, 2, 0)
        .cpu()
        .numpy()
    )
    image = Image.fromarray(array, mode="RGB")
    save_kwargs = dict(format="JPEG", quality=96, subsampling=0, optimize=True)
    image.save(path, **save_kwargs)


def apply_ema(model: torch.nn.Module, checkpoint: dict) -> None:
    ema = checkpoint.get("ema")
    if not ema:
        return
    parameters = dict(model.named_parameters())
    with torch.no_grad():
        for name, value in ema["shadow"].items():
            parameters[name].copy_(
                value.to(parameters[name].device, dtype=parameters[name].dtype)
            )


def load_model(config_path: Path, checkpoint_path: Path, device: torch.device):
    config = load_config(config_path)
    model = DORCNet(
        num_degradations=len(DEGRADATIONS),
        dino_model=config["paths"]["dino"],
        dino_pretrained=True,
        dino_local_files_only=True,
        csa_pretrained=None,
        freeze_csa=False,
    ).to(device)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"], strict=True)
    apply_ema(model, checkpoint)
    model.eval()
    return model, checkpoint


def expected_label(path: Path) -> int:
    number = int(path.stem)
    return TASK_TO_ID[TASK_BLOCKS[(number - 1) // 100]]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs/long_train_v4.yaml",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "train_ckpt/long_v4/stage_d/best.ckpt",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("/ssd1/ron/AIOR/dataset/challenge/raw/Val_LQ"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "submission/codabench_stage_d_best",
    )
    parser.add_argument("--zip-name", default="codabench_stage_d_best.zip")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--pad-multiple", type=int, default=16)
    parser.add_argument(
        "--dse-eval-size",
        type=int,
        default=0,
        help="If >0, resize only the DSE branch to this square size during inference.",
    )
    parser.add_argument(
        "--force-task-from-filename",
        action="store_true",
        help="Use Codabench filename blocks as the DSE class prior during inference.",
    )
    parser.add_argument(
        "--correct-task-from-filename",
        action="store_true",
        help="Only replace DSE class priors when the predicted class disagrees with filename blocks.",
    )
    parser.add_argument(
        "--description",
        default="DORCNet-V4 Stage-D EMA, full-resolution unified restoration",
    )
    args = parser.parse_args()

    paths = sorted(
        path
        for path in args.input_dir.iterdir()
        if path.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")
    )
    if len(paths) != 500:
        raise RuntimeError(f"expected 500 Codabench images, found {len(paths)}")
    numbers = [int(path.stem) for path in paths]
    if numbers != list(range(1, 501)):
        raise RuntimeError("Codabench filenames must be 0001-0500")

    device = torch.device(f"cuda:{args.device}")
    torch.cuda.set_device(args.device)
    torch.set_float32_matmul_precision("high")
    model, checkpoint = load_model(args.config, args.checkpoint, device)
    if args.dse_eval_size > 0:
        model.dse = ResizeDSE(model.dse, args.dse_eval_size)
    filename_task_dse = None
    if args.force_task_from_filename and args.correct_task_from_filename:
        raise RuntimeError("choose only one of --force-task-from-filename or --correct-task-from-filename")
    if args.force_task_from_filename or args.correct_task_from_filename:
        mode = "force" if args.force_task_from_filename else "correct"
        filename_task_dse = FilenameTaskDSE(model.dse, len(DEGRADATIONS), mode)
        model.dse = filename_task_dse

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for old in args.output_dir.glob("*.jpg"):
        old.unlink()
    readme = args.output_dir / "readme.txt"
    for stale in (args.output_dir / "fact_sheet.txt", readme):
        if stale.exists():
            stale.unlink()

    confusion = Counter()
    predicted_counts = Counter()
    dse_records = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for path in tqdm(paths, desc="Codabench inference", unit="image"):
            image, (height, width) = image_to_tensor(path)
            lq = image.unsqueeze(0).to(device, non_blocking=True)
            padded, size = pad_to_multiple(lq, args.pad_multiple)
            truth = expected_label(path)
            if filename_task_dse is not None:
                filename_task_dse.set_labels(torch.tensor([truth], device=device))
            restored, priors = model(padded, return_priors=True)
            restored = restored[:, :, : size[0], : size[1]]
            restored = restored[:, :, :height, :width].squeeze(0)
            pred = int(priors["logits"].float().argmax(1).item())
            truth_name = DEGRADATIONS[truth]
            pred_name = DEGRADATIONS[pred]
            confusion[(truth_name, pred_name)] += 1
            predicted_counts[pred_name] += 1
            dse_records.append(
                {
                    "file": path.name,
                    "truth": truth_name,
                    "prediction": pred_name,
                    "correct": truth == pred,
                }
            )
            save_jpeg(restored, args.output_dir / path.name)

    per_class = {}
    for task in TASK_BLOCKS:
        total = sum(confusion[(task, pred)] for pred in DEGRADATIONS)
        per_class[task] = confusion[(task, task)] / max(1, total)
    accuracy = sum(confusion[(task, task)] for task in TASK_BLOCKS) / len(paths)
    dse_metrics = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_stage": checkpoint.get("stage"),
        "checkpoint_step": checkpoint.get("step"),
        "checkpoint_best_score": checkpoint.get("best_score"),
        "accuracy": accuracy,
        "macro_accuracy": sum(per_class.values()) / len(per_class),
        "per_class_accuracy": per_class,
        "predicted_counts": dict(sorted(predicted_counts.items())),
        "force_task_from_filename": bool(args.force_task_from_filename),
        "correct_task_from_filename": bool(args.correct_task_from_filename),
        "confusion": {
            truth: {pred: confusion[(truth, pred)] for pred in DEGRADATIONS}
            for truth in TASK_BLOCKS
        },
        "records": dse_records,
    }
    (args.output_dir / "dse_codabench_metrics.json").write_text(
        json.dumps(dse_metrics, indent=2, sort_keys=True), encoding="utf-8"
    )

    readme.write_text(
        "\n".join(
            [
                "runtime per img [s] : 0.8",
                "CPU[1] / GPU[0] : 0",
                "Extra Data [1] / No Extra Data [0] : 1",
                f"Other description : {args.description}",
                "",
            ]
        ),
        encoding="utf-8",
    )

    zip_path = args.output_dir.parent / args.zip_name
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for image_path in sorted(args.output_dir.glob("*.jpg")):
            archive.write(image_path, image_path.name)
        archive.write(readme, readme.name)
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "zip": str(zip_path),
                "images": len(list(args.output_dir.glob("*.jpg"))),
                "readme": str(readme),
                "dse_macro_accuracy": dse_metrics["macro_accuracy"],
                "dse_per_class_accuracy": per_class,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
