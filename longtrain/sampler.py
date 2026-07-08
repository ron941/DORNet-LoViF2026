from __future__ import annotations

import hashlib
import random
from collections import defaultdict

from longtrain.data import DEGRADATIONS, PairRecord


TARGET_ISOLATED = ("01Blur", "08Haze", "10Rain", "11Raindrop", "14Lowlight")
TARGET_COUPLED = (
    "09Lowlight_Haze",
    "12NightRain",
    "13Rain_Haze",
    "15Lowlight_Blur",
)
AUXILIARY_ISOLATED = ("05Noise", "06JPEG")
AUXILIARY_COUPLED = (
    "02Blur_Noise",
    "03Blur_JPEG",
    "04Blur_Noise_JPEG",
    "07Noise_JPEG",
    "16Lowlight_Noise",
    "17Lowlight_JPEG",
    "18Lowlight_Blur_Noise",
    "19Lowlight_Blur_JPEG",
    "20Lowlight_Noise_JPEG",
)
FOUNDIR_LIKE_SOURCES = {"foundir", "testlq_support_foundir"}


def stable_int(*parts) -> int:
    payload = "|".join(str(part) for part in parts).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def weighted_choice(rng: random.Random, weights: dict[str, float]) -> str:
    names = list(weights)
    values = [max(0.0, float(weights[name])) for name in names]
    total = sum(values)
    if total <= 0:
        raise ValueError(f"invalid weights: {weights}")
    point = rng.random() * total
    cumulative = 0.0
    for name, value in zip(names, values):
        cumulative += value
        if point <= cumulative:
            return name
    return names[-1]


def quota_choice(weights, position, seed, window):
    return quota_choice_with_ordinal(weights, position, seed, window)[0]


def quota_choice_with_ordinal(weights, position, seed, window):
    names = list(weights)
    raw = [float(weights[name]) * window for name in names]
    counts = [int(value) for value in raw]
    remaining = window - sum(counts)
    order = sorted(
        range(len(names)),
        key=lambda index: raw[index] - counts[index],
        reverse=True,
    )
    for index in order[:remaining]:
        counts[index] += 1
    wheel = [
        name for name, count in zip(names, counts) for _ in range(count)
    ]
    block = position // window
    random.Random(stable_int(seed, block)).shuffle(wheel)
    offset = position % window
    selected = wheel[offset]
    ordinal = block * counts[names.index(selected)]
    ordinal += sum(name == selected for name in wheel[:offset])
    return selected, ordinal


class ManifestIndex:
    def __init__(self, records: list[PairRecord]):
        self.records = records
        self._query_cache = {}
        self.by_source = defaultdict(list)
        self.by_task_source = defaultdict(list)
        self.by_subset = defaultdict(list)
        self.by_category = defaultdict(list)
        for record in records:
            self.by_source[record.source].append(record)
            self.by_task_source[(record.task, record.source)].append(record)
            self.by_subset[record.subset].append(record)
            self.by_category[record.category].append(record)

    def query(
        self,
        source: str | None = None,
        task: str | None = None,
        subset: str | None = None,
        category: str | None = None,
    ) -> list[PairRecord]:
        cache_key = (source, task, subset, category)
        if cache_key in self._query_cache:
            return self._query_cache[cache_key]
        if subset is not None:
            candidates = self.by_subset.get(subset, ())
        elif source is not None and task is not None:
            candidates = self.by_task_source.get((task, source), ())
        elif category is not None:
            candidates = self.by_category.get(category, ())
        elif source is not None:
            candidates = self.by_source.get(source, ())
        else:
            candidates = self.records
        result = tuple(
            record
            for record in candidates
            if (source is None or record.source == source)
            and (task is None or record.task == task)
            and (category is None or record.category == category)
        )
        self._query_cache[cache_key] = result
        return result


class StageBatchSampler:
    """Deterministic hierarchical sampler keyed by successful optimizer step."""

    def __init__(self, records: list[PairRecord], config: dict, stage: str, seed: int):
        self.index = ManifestIndex(records)
        self.config = config
        self.stage = stage.lower()
        self.seed = seed
        self.dynamic_task_weights = {name: 1.0 for name in DEGRADATIONS}
        self._cycle_cache = {}

    def state_dict(self) -> dict:
        return {"dynamic_task_weights": dict(self.dynamic_task_weights)}

    def load_state_dict(self, state: dict):
        self.dynamic_task_weights.update(state.get("dynamic_task_weights", {}))

    def update_dynamic_weights(self, previous: dict, current: dict):
        for task in DEGRADATIONS:
            if task not in current or task not in previous:
                continue
            delta = current[task] - previous[task]
            factor = 1.10 if delta < 0 else 0.95
            self.dynamic_task_weights[task] = min(
                1.2, max(0.8, self.dynamic_task_weights[task] * factor)
            )

    def epoch_size_samples(self) -> int | None:
        if self.stage != "c1":
            return None
        records = set()
        for task, source_weights in self.config["class_sources"].items():
            for source in source_weights:
                records.update(
                    record.uid
                    for record in self._source_candidates(task, source)
                )
        records.update(
            record.uid
            for record in self.index.query(
                source="foundir", category="auxiliary_isolated"
            )
        )
        return len(records)

    def sample(self, successful_step: int, attempt: int, micro_step: int = 0):
        seed = stable_int(self.seed, self.stage, successful_step, attempt, micro_step)
        rng = random.Random(seed)
        used_clips = set()
        used_uids = set()
        batch_size = int(self.config["physical_batch"])
        accumulation = max(1, int(self.config.get("accumulation", 1)))
        draw_step = successful_step * accumulation + micro_step
        if self.stage == "a":
            records = self._stage_a(rng, batch_size, draw_step, used_clips, used_uids)
        elif self.stage == "b":
            records = self._stage_b(rng, batch_size, draw_step, used_clips, used_uids)
        elif self.stage == "c1":
            records = self._stage_c1(rng, batch_size, draw_step, used_clips, used_uids)
        elif self.stage == "c2":
            records = self._stage_c2(rng, batch_size, draw_step, used_clips, used_uids)
        elif self.stage == "d":
            records = self._stage_d(rng, batch_size, draw_step, used_clips, used_uids)
        elif self.stage == "e":
            records = self._stage_e(rng, batch_size, draw_step, used_clips, used_uids)
        elif self.stage == "f":
            records = self._stage_f(rng, batch_size, draw_step, used_clips, used_uids)
        elif self.stage == "g":
            records = self._stage_g(rng, batch_size, draw_step, used_clips, used_uids)
        elif self.stage in ("h", "i", "j"):
            records = self._stage_h_or_i(rng, batch_size, draw_step, used_clips, used_uids)
        else:
            raise ValueError(f"unknown stage: {self.stage}")
        if len(records) != batch_size:
            raise RuntimeError(
                f"sampler returned {len(records)} records for batch {batch_size}"
            )
        return records

    def _foundir_offset(self, subset: str, step: int) -> int:
        stride = self._foundir_variant_stride()
        if stride <= 1:
            return 0
        virtual_epoch = step // 5000
        return stable_int(self.seed, self.stage, virtual_epoch, subset) % stride

    def _foundir_variant_stride(self) -> int:
        return max(1, int(self.config.get("foundir_variant_stride", 8)))

    def _pick(
        self,
        rng,
        candidates,
        step,
        used_clips,
        used_uids,
    ):
        if not candidates:
            raise RuntimeError(f"empty sampler pool in stage {self.stage}")
        for _ in range(512):
            record = candidates[rng.randrange(len(candidates))]
            if record.uid in used_uids:
                continue
            if record.source in FOUNDIR_LIKE_SOURCES:
                stride = self._foundir_variant_stride()
                if (
                    record.source == "foundir"
                    and stride > 1
                    and record.local_index % stride != self._foundir_offset(record.subset, step)
                ):
                    continue
                clip_key = (record.subset, record.clip_group)
                if clip_key in used_clips:
                    continue
                used_clips.add(clip_key)
            used_uids.add(record.uid)
            return record
        raise RuntimeError("unable to satisfy unique uid/FoundIR clip constraint")

    def _pick_cycled(
        self,
        candidates,
        pool_key,
        draw_index,
        step,
        used_clips,
        used_uids,
        filter_foundir=True,
    ):
        virtual_epoch = step // 5000
        cycle_epoch = virtual_epoch if filter_foundir else "all"
        filtered_key = ("filtered", pool_key, cycle_epoch)
        pool = self._cycle_cache.get(filtered_key)
        if pool is None:
            pool = tuple(
                record
                for record in candidates
                if not filter_foundir
                or record.source != "foundir"
                or self._foundir_variant_stride() <= 1
                or record.local_index % self._foundir_variant_stride()
                == self._foundir_offset(record.subset, step)
            )
            if not pool:
                raise RuntimeError(f"empty cycled pool: {pool_key}")
            self._cycle_cache[filtered_key] = pool

        cycle = draw_index // len(pool)
        permutation_key = ("permutation", pool_key, cycle_epoch, cycle)
        permutation = self._cycle_cache.get(permutation_key)
        if permutation is None:
            permutation = list(pool)
            random.Random(
                stable_int(self.seed, self.stage, pool_key, cycle_epoch, cycle)
            ).shuffle(permutation)
            self._cycle_cache[permutation_key] = permutation

        start = draw_index % len(permutation)
        for offset in range(min(512, len(permutation))):
            record = permutation[(start + offset) % len(permutation)]
            if record.uid in used_uids:
                continue
            if record.source in FOUNDIR_LIKE_SOURCES:
                clip_key = (record.subset, record.clip_group)
                if clip_key in used_clips:
                    continue
                used_clips.add(clip_key)
            used_uids.add(record.uid)
            return record
        raise RuntimeError("unable to satisfy cycled pool constraints")

    def _source_candidates(self, task: str, alias: str):
        if alias == "foundir":
            return self.index.query(
                source="foundir", task=task, category="target_isolated"
            )
        if alias == "foundir10":
            return self.index.query(subset="10Rain")
        if alias == "foundir11":
            return self.index.query(subset="11Raindrop")
        return self.index.query(source=alias, task=task)

    def _pick_task_source(
        self, rng, task, source_weights, step, used_clips, used_uids
    ):
        alias = weighted_choice(rng, source_weights)
        return self._pick(
            rng,
            self._source_candidates(task, alias),
            step,
            used_clips,
            used_uids,
        )

    def _stage_a(self, rng, batch_size, step, used_clips, used_uids):
        if batch_size % len(DEGRADATIONS):
            raise ValueError("Stage A batch must be divisible by five")
        per_class = batch_size // len(DEGRADATIONS)
        result = []
        for task in DEGRADATIONS:
            for _ in range(per_class):
                result.append(
                    self._pick_task_source(
                        rng,
                        task,
                        self.config["class_sources"][task],
                        step,
                        used_clips,
                        used_uids,
                    )
                )
        rng.shuffle(result)
        return result

    def _stage_b(self, rng, batch_size, step, used_clips, used_uids):
        result = []
        for _ in range(batch_size):
            source = weighted_choice(rng, self.config["source_weights"])
            if source == "foundir":
                category = weighted_choice(rng, self.config["foundir_categories"])
                candidates = self.index.query(source="foundir", category=category)
            else:
                candidates = self.index.query(source=source)
            result.append(
                self._pick(rng, candidates, step, used_clips, used_uids)
            )
        return result

    def _stage_c1(self, rng, batch_size, step, used_clips, used_uids):
        result = []
        for slot in range(batch_size):
            position = step * batch_size + slot
            bucket, bucket_ordinal = quota_choice_with_ordinal(
                self.config["bucket_weights"],
                position,
                stable_int(self.seed, self.stage, "bucket"),
                100,
            )
            if bucket == "NoiseJPEG":
                candidates = self.index.query(
                    source="foundir", category="auxiliary_isolated"
                )
                record = self._pick_cycled(
                    candidates,
                    "NoiseJPEG/foundir",
                    bucket_ordinal,
                    step,
                    used_clips,
                    used_uids,
                )
            else:
                source, source_ordinal = quota_choice_with_ordinal(
                    self.config["class_sources"][bucket],
                    bucket_ordinal,
                    stable_int(self.seed, self.stage, bucket, "source"),
                    100,
                )
                record = self._pick_cycled(
                    self._source_candidates(bucket, source),
                    f"{bucket}/{source}",
                    source_ordinal,
                    step,
                    used_clips,
                    used_uids,
                )
            result.append(record)
        return result

    def _stage_c2(self, rng, batch_size, step, used_clips, used_uids):
        result = []
        for slot in range(batch_size):
            position = step * batch_size + slot
            bucket = quota_choice(
                self.config["bucket_weights"],
                position,
                stable_int(self.seed, self.stage, "bucket"),
                60,
            )
            if bucket in ("target_coupled", "auxiliary_coupled"):
                subsets = (
                    TARGET_COUPLED
                    if bucket == "target_coupled"
                    else AUXILIARY_COUPLED
                )
                subset = rng.choice(subsets)
                candidates = self.index.query(subset=subset)
                record = self._pick(rng, candidates, step, used_clips, used_uids)
            elif bucket == "NoiseJPEG":
                subset = rng.choice(AUXILIARY_ISOLATED)
                record = self._pick(
                    rng,
                    self.index.query(subset=subset),
                    step,
                    used_clips,
                    used_uids,
                )
            else:
                record = self._pick_task_source(
                    rng,
                    bucket,
                    self.config["class_sources"][bucket],
                    step,
                    used_clips,
                    used_uids,
                )
            result.append(record)
        return result

    def _stage_h_or_i(self, rng, batch_size, step, used_clips, used_uids):
        result = []
        for slot in range(batch_size):
            position = step * batch_size + slot
            bucket, bucket_ordinal = quota_choice_with_ordinal(
                self.config["bucket_weights"],
                position,
                stable_int(self.seed, self.stage, "bucket"),
                100,
            )
            if bucket in ("target_coupled", "auxiliary_coupled"):
                subsets = (
                    self.config.get("target_coupled_subsets") or TARGET_COUPLED
                    if bucket == "target_coupled"
                    else self.config.get("auxiliary_coupled_subsets") or AUXILIARY_COUPLED
                )
                subset_weights = {subset: 1.0 for subset in subsets}
                subset, subset_ordinal = quota_choice_with_ordinal(
                    subset_weights,
                    bucket_ordinal,
                    stable_int(self.seed, self.stage, bucket, "subset"),
                    len(subset_weights),
                )
                record = self._pick_cycled(
                    self.index.query(subset=subset),
                    f"{self.stage}/{bucket}/{subset}",
                    subset_ordinal,
                    step,
                    used_clips,
                    used_uids,
                )
            elif bucket == "NoiseJPEG":
                subset_weights = {
                    subset: 1.0
                    for subset in self.config.get(
                        "noise_jpeg_subsets", AUXILIARY_ISOLATED
                    )
                }
                subset, subset_ordinal = quota_choice_with_ordinal(
                    subset_weights,
                    bucket_ordinal,
                    stable_int(self.seed, self.stage, bucket, "subset"),
                    len(subset_weights),
                )
                record = self._pick_cycled(
                    self.index.query(subset=subset),
                    f"{self.stage}/{bucket}/{subset}",
                    subset_ordinal,
                    step,
                    used_clips,
                    used_uids,
                )
            else:
                source, source_ordinal = quota_choice_with_ordinal(
                    self.config["class_sources"][bucket],
                    bucket_ordinal,
                    stable_int(self.seed, self.stage, bucket, "source"),
                    100,
                )
                record = self._pick_cycled(
                    self._source_candidates(bucket, source),
                    f"{self.stage}/{bucket}/{source}",
                    source_ordinal,
                    step,
                    used_clips,
                    used_uids,
                )
            result.append(record)
        return result

    @staticmethod
    def _d_has_external(step):
        if step < 50000:
            return True
        if step < 120000:
            return step % 2 == 0
        return step % 10 < 3

    @staticmethod
    def _d_external_ordinal(step):
        if step < 50000:
            return step
        if step < 120000:
            return 50000 + (step - 50000) // 2
        relative = step - 120000
        return 85000 + (relative // 10) * 3 + relative % 10

    def _stage_d(self, rng, batch_size, step, used_clips, used_uids):
        if batch_size != 6:
            raise ValueError("Stage D schedule requires physical batch 6")
        result = [
            self._pick(
                rng,
                self.index.query(source="challenge", task=task),
                step,
                used_clips,
                used_uids,
            )
            for task in DEGRADATIONS
        ]
        if self._d_has_external(step):
            task, task_ordinal = quota_choice_with_ordinal(
                self.config["external_task_weights"],
                self._d_external_ordinal(step),
                stable_int(self.seed, self.stage, "external_task"),
                100,
            )
            source, source_ordinal = quota_choice_with_ordinal(
                self.config["external_class_sources"][task],
                task_ordinal,
                stable_int(self.seed, self.stage, task, "external_source"),
                100,
            )
            candidates = self.index.query(source=source, task=task)
            result.append(
                self._pick_cycled(
                    candidates,
                    f"d_external/{task}/{source}",
                    source_ordinal,
                    step,
                    used_clips,
                    used_uids,
                    filter_foundir=False,
                )
            )
        else:
            task = weighted_choice(rng, self.dynamic_task_weights)
            result.append(
                self._pick(
                    rng,
                    self.index.query(source="challenge", task=task),
                    step,
                    used_clips,
                    used_uids,
                )
            )
        return result

    def _stage_e(self, rng, batch_size, step, used_clips, used_uids):
        result = []
        for slot in range(batch_size):
            position = step * batch_size + slot
            source = quota_choice(
                self.config["source_weights"],
                position,
                stable_int(self.seed, self.stage, "source"),
                100,
            )
            if source == "challenge":
                task = rng.choice(DEGRADATIONS)
                candidates = self.index.query(source=source, task=task)
            elif source == "weatherbench":
                task = rng.choice(("Haze", "Rain", "Snow"))
                candidates = self.index.query(source=source, task=task)
            elif source == "foundir":
                subset = rng.choice(TARGET_ISOLATED)
                candidates = self.index.query(subset=subset)
            else:
                task = rng.choice(("Blur", "Haze", "Lowlight", "Rain"))
                candidates = self.index.query(source=source, task=task)
            result.append(
                self._pick(rng, candidates, step, used_clips, used_uids)
            )
        return result

    def _stage_f(self, rng, batch_size, step, used_clips, used_uids):
        result = []
        tier_weights = self.config["tier_weights"]
        task_weights = self.config.get(
            "task_weights", {task: 1.0 for task in DEGRADATIONS}
        )
        for slot in range(batch_size):
            position = step * batch_size + slot
            tier, tier_ordinal = quota_choice_with_ordinal(
                tier_weights,
                position,
                stable_int(self.seed, self.stage, "tier"),
                100,
            )
            task, task_ordinal = quota_choice_with_ordinal(
                task_weights,
                tier_ordinal,
                stable_int(self.seed, self.stage, tier, "task"),
                100,
            )
            candidates = self.index.query(category=tier, task=task)
            if not candidates:
                candidates = self.index.query(category=tier)
            result.append(
                self._pick_cycled(
                    candidates,
                    f"{tier}/{task}",
                    task_ordinal,
                    step,
                    used_clips,
                    used_uids,
                    filter_foundir=False,
                )
            )
        return result

    def _stage_g(self, rng, batch_size, step, used_clips, used_uids):
        result = []
        group_weights = self.config["group_weights"]
        tier_weights = self.config["tier_weights"]
        task_weights = self.config.get(
            "task_weights", {task: 1.0 for task in DEGRADATIONS}
        )
        for slot in range(batch_size):
            position = step * batch_size + slot
            group, group_ordinal = quota_choice_with_ordinal(
                group_weights,
                position,
                stable_int(self.seed, self.stage, "group"),
                100,
            )
            task, task_ordinal = quota_choice_with_ordinal(
                task_weights,
                group_ordinal,
                stable_int(self.seed, self.stage, group, "task"),
                100,
            )
            if group == "coda_near":
                tier, tier_ordinal = quota_choice_with_ordinal(
                    tier_weights,
                    task_ordinal,
                    stable_int(self.seed, self.stage, "coda_tier"),
                    100,
                )
                candidates = self.index.query(
                    category=f"coda_{tier}",
                    task=task,
                )
                pool_key = f"g/{group}/{tier}/{task}"
                draw_index = tier_ordinal
            else:
                candidates = self.index.query(category=group, task=task)
                pool_key = f"g/{group}/{task}"
                draw_index = task_ordinal
            if not candidates and group == "replay_external":
                candidates = self.index.query(category="replay_challenge", task=task)
            if not candidates:
                raise RuntimeError(f"empty Stage G pool: group={group}, task={task}")
            result.append(
                self._pick_cycled(
                    candidates,
                    pool_key,
                    draw_index,
                    step,
                    used_clips,
                    used_uids,
                    filter_foundir=False,
                )
            )
        return result
