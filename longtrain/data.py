from __future__ import annotations

import hashlib
import json
import math
import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}
DEGRADATIONS = ("Blur", "Haze", "Lowlight", "Rain", "Snow")
DEGRADATION_TO_ID = {name: index for index, name in enumerate(DEGRADATIONS)}


@dataclass(frozen=True)
class PairRecord:
    uid: str
    source: str
    split: str
    task: str
    subset: str
    lq_path: str
    gt_path: str
    frame_id: int
    local_index: int
    clip_group: int
    dse_label: int
    is_coupled: bool
    category: str

    @classmethod
    def from_dict(cls, value: dict) -> "PairRecord":
        return cls(**value)


def write_jsonl(path: Path, records) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            value = asdict(record) if isinstance(record, PairRecord) else record
            line = json.dumps(value, sort_keys=True, ensure_ascii=True) + "\n"
            handle.write(line)
            digest.update(line.encode())
    sha = digest.hexdigest()
    path.with_suffix(path.suffix + ".sha256").write_text(
        f"{sha}  {path.name}\n", encoding="ascii"
    )
    return sha


def read_jsonl(path: str | Path) -> list[PairRecord]:
    path = Path(path)
    return [
        PairRecord.from_dict(json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def manifest_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _resize_pair(lq: Image.Image, gt: Image.Image, crop_size: int):
    width, height = lq.size
    if min(width, height) >= crop_size:
        return lq, gt
    scale = crop_size / min(width, height)
    size = (math.ceil(width * scale), math.ceil(height * scale))
    return (
        lq.resize(size, Image.Resampling.BICUBIC),
        gt.resize(size, Image.Resampling.BICUBIC),
    )


def _to_tensor(image: Image.Image) -> torch.Tensor:
    array = np.asarray(image, dtype=np.float32)
    return torch.from_numpy(array).permute(2, 0, 1).div_(255.0)


def load_pair(
    record: PairRecord,
    crop_size: int | None,
    augment: bool,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    with Image.open(record.lq_path) as image:
        lq = image.convert("RGB")
    with Image.open(record.gt_path) as image:
        gt = image.convert("RGB")
    if lq.size != gt.size:
        raise ValueError(
            f"pair size mismatch: {record.lq_path}={lq.size}, "
            f"{record.gt_path}={gt.size}"
        )
    rng = random.Random(seed)
    if crop_size is not None:
        lq, gt = _resize_pair(lq, gt, crop_size)
        width, height = lq.size
        left = rng.randint(0, width - crop_size)
        top = rng.randint(0, height - crop_size)
        box = (left, top, left + crop_size, top + crop_size)
        lq, gt = lq.crop(box), gt.crop(box)
    if augment:
        rotation = rng.randrange(4)
        if rotation:
            angle = (0, 90, 180, 270)[rotation]
            lq = lq.rotate(angle)
            gt = gt.rotate(angle)
        if rng.random() < 0.5:
            lq = lq.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            gt = gt.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if rng.random() < 0.5:
            lq = lq.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            gt = gt.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    return _to_tensor(lq), _to_tensor(gt)


class PairedBatchLoader:
    def __init__(self, num_workers: int):
        self.num_workers = max(1, num_workers)
        self.executor = ThreadPoolExecutor(max_workers=self.num_workers)

    def load(
        self,
        records: list[PairRecord],
        crop_size: int | None,
        augment: bool,
        seed: int,
    ) -> dict:
        futures = [
            self.executor.submit(
                load_pair,
                record,
                crop_size,
                augment,
                seed + index * 1000003,
            )
            for index, record in enumerate(records)
        ]
        pairs = [future.result() for future in futures]
        labels = torch.tensor([record.dse_label for record in records], dtype=torch.long)
        return {
            "lq": torch.stack([pair[0] for pair in pairs]),
            "gt": torch.stack([pair[1] for pair in pairs]),
            "labels": labels,
            "records": records,
        }

    def close(self):
        self.executor.shutdown(wait=True)


def pad_to_multiple(tensor: torch.Tensor, multiple: int):
    height, width = tensor.shape[-2:]
    pad_h = (multiple - height % multiple) % multiple
    pad_w = (multiple - width % multiple) % multiple
    if not pad_h and not pad_w:
        return tensor, (height, width)
    mode = "reflect" if height > pad_h and width > pad_w else "replicate"
    return F.pad(tensor, (0, pad_w, 0, pad_h), mode=mode), (height, width)
