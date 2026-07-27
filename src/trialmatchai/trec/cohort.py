"""Deterministic topic-subset ("cohort") selection for the TREC runner.

Run TrialMatchAI on a fixed, recorded subset of ONE track's patient topics while
keeping that track's **full judged-trial pool as the search space**. Only which
patients are matched changes: the per-track index is still built from the whole
track's qrels (``runner`` passes the unrestricted ``nct_filter`` to
``build_index``), so every cohort patient is scored against the same cohort-wide
judged union both baseline papers require — never a pool shrunk to the subset's
own qrels.

The chosen ids are pinned in a manifest at ``<data>/trec/cohorts/trec<key>_<name>.json``.
That manifest is the durable record: a re-run reuses the pinned ids (so resume
skips already-matched patients), and a *new* cohort excludes ids already claimed
by sibling manifests, so successive batches are disjoint by construction — which
is what prevents repeat work across runs.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from trialmatchai.interop.exporters import profile_to_matching_summary
from trialmatchai.trec.corpus import TrackSpec
from trialmatchai.trec.topics import build_profile_from_topic, load_track_topics
from trialmatchai.utils.logging_config import setup_logging

logger = setup_logging(__name__)

MANIFEST_SCHEMA = 1


@dataclass(frozen=True)
class CohortContext:
    """Resolved cohort paths + the pinned patient ids (a subset of one track)."""

    name: str
    ids: list[str]
    manifest_path: Path
    profile_dir: Path
    summary_dir: Path
    output_dir: Path


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def cohort_dir_root(spec: TrackSpec) -> Path:
    """Where cohort manifests live — next to the topics/qrels caches."""
    return Path(spec.trec_dir) / "cohorts"


def _paths(spec: TrackSpec, results_root: Path, name: str) -> dict[str, Path]:
    tag = f"trec{spec.key}_{name}"
    patients_base = spec.profile_dir.parent.parent  # .../data/patients
    return {
        "manifest": cohort_dir_root(spec) / f"{tag}.json",
        "profile_dir": patients_base / tag / "profiles",
        "summary_dir": patients_base / tag / "summaries",
        "output_dir": Path(results_root) / f"results_{tag}",
    }


def read_topics_file(path: str | Path) -> list[str]:
    """Read explicit patient ids from a file (one per line; ``#`` comments allowed)."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    ids = [ln.strip() for ln in lines]
    return [i for i in ids if i and not i.startswith("#")]


def _sibling_claimed_ids(spec: TrackSpec, exclude_name: str) -> tuple[set[str], list[str]]:
    """Ids already claimed by OTHER cohort manifests for this track (for disjointness).

    Returns (claimed_ids, honored_cohort_names). Unreadable manifests are skipped
    with a warning rather than silently ignored.
    """
    root = cohort_dir_root(spec)
    claimed: set[str] = set()
    honored: list[str] = []
    if not root.is_dir():
        return claimed, honored
    for p in sorted(root.glob(f"trec{spec.key}_*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            logger.warning("Skipping unreadable cohort manifest %s", p)
            continue
        if data.get("cohort") == exclude_name:
            continue
        ids = data.get("selected_ids", [])
        if ids:
            claimed.update(ids)
            honored.append(str(data.get("cohort", p.stem)))
    return claimed, honored


def select_ids(
    all_ids: list[str],
    *,
    size: int,
    seed: int,
    exclude: set[str] | tuple[str, ...] = (),
) -> list[str]:
    """Deterministic seeded random subset of ``size`` ids, excluding ``exclude``.

    The population is sorted first so the draw is reproducible from (seed, size,
    exclude) regardless of dict/glob ordering. Raises if too few ids remain.
    """
    pool = sorted(set(all_ids) - set(exclude))
    if len(pool) < size:
        raise ValueError(
            f"Cohort needs {size} topics but only {len(pool)} remain after excluding "
            f"{len(set(exclude))} already-claimed id(s) (track has {len(set(all_ids))} total)."
        )
    rng = random.Random(seed)
    return sorted(rng.sample(pool, size))


def _write_inputs(
    spec: TrackSpec,
    ids: list[str],
    topics: dict[str, str],
    profile_dir: Path,
    summary_dir: Path,
) -> None:
    """Materialize canonical profile+summary for each selected id.

    Identical construction to ``topics.import_topics`` (same
    ``build_profile_from_topic`` / ``profile_to_matching_summary``), so cohort
    inputs are byte-for-byte what a full-track import would have produced — only
    the id set differs. Summary written first, profile last as the completion
    marker (a crash mid-write re-materializes rather than orphaning a profile).
    """
    profile_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for pid in ids:
        prof_path = profile_dir / f"{pid}.json"
        summ_path = summary_dir / f"{pid}.json"
        if prof_path.exists() and summ_path.exists():
            continue
        profile = build_profile_from_topic(pid, topics[pid])
        summ_path.write_text(
            json.dumps(profile_to_matching_summary(profile), indent=2), encoding="utf-8"
        )
        prof_path.write_text(
            profile.model_dump_json(indent=2, exclude_none=True), encoding="utf-8"
        )
        written += 1
    logger.info(
        "Cohort '%s': %s profiles ready (%s newly written) in %s",
        spec.key,
        len(ids),
        written,
        profile_dir,
    )


def resolve_cohort(
    spec: TrackSpec,
    *,
    name: str,
    size: int,
    seed: int,
    results_root: str | Path,
    explicit_ids: list[str] | None = None,
    exclude_prior: bool = True,
) -> CohortContext:
    """Resolve (and pin, on first use) a named cohort for one track.

    If the manifest already exists its ids are reused verbatim (reproducible +
    resumable). Otherwise the ids are chosen — from ``explicit_ids`` when given,
    else a seeded random draw excluding ids claimed by sibling cohorts — and the
    manifest is written. Cohort profile/summary inputs are materialized either
    way; the track's full qrels pool (the search space) is resolved by the caller
    and is unaffected by this selection.
    """
    paths = _paths(spec, Path(results_root), name)
    manifest_path = paths["manifest"]

    # Topic ids (and raw text) come from the official source, same as import_topics.
    topics = load_track_topics(spec.key, Path(spec.trec_dir))
    all_ids = sorted(topics)

    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        selected = list(manifest.get("selected_ids", []))
        missing = [i for i in selected if i not in topics]
        if missing:
            raise ValueError(
                f"Cohort manifest {manifest_path} lists ids not in track {spec.key}: "
                f"{missing[:5]}{'...' if len(missing) > 5 else ''}"
            )
        logger.info(
            "Cohort '%s': reusing %s pinned id(s) from %s", name, len(selected), manifest_path
        )
    else:
        if explicit_ids is not None:
            selected = sorted(set(explicit_ids))
            unknown = [i for i in selected if i not in topics]
            if unknown:
                raise ValueError(
                    f"--topics-file has ids not in track {spec.key}: "
                    f"{unknown[:5]}{'...' if len(unknown) > 5 else ''}"
                )
            if not selected:
                raise ValueError("--topics-file resolved to zero ids")
            selection_meta = {"method": "explicit", "size": len(selected)}
            claimed_ct = 0
            honored: list[str] = []
        else:
            claimed, honored = (
                _sibling_claimed_ids(spec, name) if exclude_prior else (set(), [])
            )
            selected = select_ids(all_ids, size=size, seed=seed, exclude=claimed)
            selection_meta = {"method": "seeded_random", "seed": seed, "size": size}
            claimed_ct = len(claimed)
        manifest = {
            "tmai_schema": MANIFEST_SCHEMA,
            "track": spec.key,
            "id_prefix": spec.id_prefix,
            "cohort": name,
            "selection": selection_meta,
            "candidate_pool_size": len(all_ids),
            "excluded_claimed_ids": claimed_ct,
            "disjoint_from": honored,
            "selected_ids": selected,
            "created_at": _now_iso(),
        }
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        logger.info(
            "Cohort '%s': selected %s/%s id(s)%s -> %s",
            name,
            len(selected),
            len(all_ids),
            f" (disjoint from {', '.join(honored)})" if honored else "",
            manifest_path,
        )

    _write_inputs(spec, selected, topics, paths["profile_dir"], paths["summary_dir"])
    return CohortContext(
        name=name,
        ids=selected,
        manifest_path=manifest_path,
        profile_dir=paths["profile_dir"],
        summary_dir=paths["summary_dir"],
        output_dir=paths["output_dir"],
    )
