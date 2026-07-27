"""Cohort subset selection for the TREC runner.

Guards the invariants that make a 25-of-N subset faithful and repeatable:
deterministic seeded draw, disjoint successive batches, and a pinned manifest
that a re-run reuses. The search-space guarantee itself (index built from the
FULL-track qrels, not the subset) lives in the runner and is covered by
test_trec_reproduction.test_corpus_ncts_is_union_of_judged_trials.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from trialmatchai.trec import cohort as cohort_mod
from trialmatchai.trec.cohort import read_topics_file, resolve_cohort, select_ids
from trialmatchai.trec.corpus import TrackSpec


def _spec(tmp: Path) -> TrackSpec:
    data = tmp / "data"
    return TrackSpec(
        key="21",
        id_prefix="trec-2021",
        trec_dir=data / "trec",
        profile_dir=data / "patients" / "trec21" / "profiles",
        summary_dir=data / "patients" / "trec21" / "summaries",
        db_path=data / "search_21",
        output_dir=tmp / "results_trec21",
    )


ALL_IDS = [f"trec-2021{n}" for n in range(1, 76)]  # 75 topics, like the real track


def test_select_ids_is_deterministic_for_a_seed():
    a = select_ids(ALL_IDS, size=25, seed=20210427)
    b = select_ids(ALL_IDS, size=25, seed=20210427)
    assert a == b
    assert len(a) == 25
    assert set(a).issubset(ALL_IDS)
    assert a == sorted(a)  # returned sorted for stable downstream ordering


def test_select_ids_differs_across_seeds():
    assert select_ids(ALL_IDS, size=25, seed=1) != select_ids(ALL_IDS, size=25, seed=2)


def test_select_ids_excludes_claimed():
    first = set(select_ids(ALL_IDS, size=25, seed=7))
    second = select_ids(ALL_IDS, size=25, seed=7, exclude=first)
    assert first.isdisjoint(second)  # disjoint batch even with the SAME seed
    assert len(second) == 25


def test_select_ids_raises_when_pool_too_small():
    with pytest.raises(ValueError):
        select_ids(ALL_IDS[:10], size=25, seed=1)


def test_read_topics_file_strips_blanks_and_comments(tmp_path):
    f = tmp_path / "ids.txt"
    f.write_text("# batch\ntrec-20211\n\n  trec-20212  \n#skip\n", encoding="utf-8")
    assert read_topics_file(f) == ["trec-20211", "trec-20212"]


def test_resolve_cohort_pins_manifest_and_materializes_inputs(tmp_path, monkeypatch):
    topics = {pid: f"A 40-year-old patient, case {pid}." for pid in ALL_IDS}
    monkeypatch.setattr(cohort_mod, "load_track_topics", lambda track, trec_dir: topics)
    spec = _spec(tmp_path)

    ctx = resolve_cohort(spec, name="batch01", size=25, seed=20210427, results_root=tmp_path)

    assert len(ctx.ids) == 25
    assert ctx.manifest_path.exists()
    # inputs written for exactly the 25 chosen patients
    assert sorted(p.stem for p in ctx.profile_dir.glob("*.json")) == ctx.ids
    assert sorted(p.stem for p in ctx.summary_dir.glob("*.json")) == ctx.ids
    # output dir is cohort-scoped, not the full-track results dir
    assert ctx.output_dir == tmp_path / "results_trec21_batch01"

    # re-resolve reuses the pinned ids (reproducible + resumable), does not re-draw
    again = resolve_cohort(spec, name="batch01", size=25, seed=999, results_root=tmp_path)
    assert again.ids == ctx.ids


def test_second_cohort_is_disjoint_from_first(tmp_path, monkeypatch):
    topics = {pid: f"case {pid}" for pid in ALL_IDS}
    monkeypatch.setattr(cohort_mod, "load_track_topics", lambda track, trec_dir: topics)
    spec = _spec(tmp_path)

    b1 = resolve_cohort(spec, name="batch01", size=25, seed=5, results_root=tmp_path)
    b2 = resolve_cohort(spec, name="batch02", size=25, seed=5, results_root=tmp_path)

    assert set(b1.ids).isdisjoint(b2.ids)  # sibling manifest excluded
    manifest = b2.manifest_path.read_text(encoding="utf-8")
    assert "batch01" in manifest  # disjoint_from records the honored sibling
