"""Stage selection and CSV resumption without models or external services."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import pytest
from PIL import Image

from ftn_detects_baby_gear.cli import build_parser, config_from_args
from ftn_detects_baby_gear.config import ITEM_COLUMNS, BabyGearConfig
from ftn_detects_baby_gear.pipeline import BabyGearPipeline, STAGES


@pytest.mark.parametrize("argv,expected", [
    ([], ["detect", "segment", "attributes", "report"]),
    (["--with-colors"], ["detect", "segment", "attributes", "colors", "report"]),
    (["--with-validation"], STAGES),
    (["--from-stage", "report"], ["report"]),
    (["--from-stage", "colors"], ["colors", "report"]),
    (["--to-stage", "colors"], ["detect", "segment", "attributes", "colors"]),
    (["--to-stage", "attributes"], ["detect", "segment", "attributes"]),
    (["--no-reports"], ["detect", "segment", "attributes"]),
    (["--with-colors", "--skip-validation"], ["detect", "segment", "attributes", "colors", "report"]),
])
def test_cli_stage_selection(monkeypatch: pytest.MonkeyPatch, argv: list[str], expected: list[str]) -> None:
    # Do not let a developer's environment change the stage defaults under test.
    monkeypatch.setenv("BABY_GEAR_COLOR_EXTRACTION", "false")
    monkeypatch.setenv("BABY_GEAR_COLOR_VALIDATION", "false")
    monkeypatch.setenv("BABY_GEAR_WRITE_REPORTS", "true")
    args = build_parser().parse_args(argv)
    pipeline = BabyGearPipeline(config_from_args(args))
    called = []
    for stage in STAGES:
        monkeypatch.setattr(pipeline, stage, lambda stage=stage: called.append(stage))
    state = pipeline.run(from_stage=args.from_stage, to_stage=args.to_stage)
    assert called == expected and state.stages_run == expected


def test_reversed_stage_range_is_rejected() -> None:
    args = build_parser().parse_args([])
    with pytest.raises(ValueError, match="--from-stage must come before --to-stage"):
        BabyGearPipeline(BabyGearConfig()).run(from_stage="report", to_stage="attributes")


def test_resume_writes_report_without_models(tmp_path: Path) -> None:
    image_path = tmp_path / "baby_gear.jpg"
    Image.new("RGB", (100, 100), "gray").save(image_path)
    cfg = BabyGearConfig(output_root=tmp_path, write_reports=True)
    pd.DataFrame([{"image_path": str(image_path), "status": "ok"}]).to_csv(cfg.image_results_csv, index=False)
    items = pd.DataFrame([{"image_path": str(image_path), "object_id": "image_object_001", "object_number": 1, "item_name": "tent", "cutout_path": str(image_path), "sam_status": "ok:text_only"}])
    items.to_csv(cfg.sam3_results_csv, index=False)
    items.assign(qwen_label="tent").to_csv(cfg.baby_gear_items_csv, index=False)
    pipeline = BabyGearPipeline(cfg)
    pipeline.run(from_stage="report")
    assert "tent" in (cfg.report_dir / "detections.html").read_text(encoding="utf-8")
    assert pipeline._qwen is None and pipeline._sam3 is None
    
    assert not (cfg.output_root / "processing_times.csv").exists()


def test_segment_resumes_original_detections(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from ftn_detects_baby_gear import sam3_segmentation

    cfg = BabyGearConfig(output_root=tmp_path)
    detected = pd.DataFrame([dict.fromkeys(ITEM_COLUMNS)]).assign(image_path="a", item_name="tent", object_number=1)
    detected.to_csv(cfg.object_detections_csv, index=False)
    segmented = pd.concat([detected] * 3, ignore_index=True).assign(sam_status=["ok:text_only", "duplicate_suppressed", "no_masks"])
    segmented.to_csv(cfg.sam3_results_csv, index=False)
    pipeline = BabyGearPipeline(cfg, sam3=object())
    pipeline.state.image_df = pd.DataFrame({"image_path": ["a", "b"]})

    def segment(items: pd.DataFrame, *args: Any, **kwargs: Any) -> pd.DataFrame:
        assert len(items) == 1
        return segmented

    monkeypatch.setattr(sam3_segmentation, "run_sam3_cutouts", segment)
    pipeline.segment()
    assert pipeline.state.image_df["sam_objects_segmented"].tolist() == [1, 0]
    assert pipeline.state.image_df["sam_duplicates_removed"].tolist() == [1, 0]


def test_sam3_preserves_overlapping_products_and_components() -> None:
    from ftn_detects_baby_gear.sam3_segmentation import suppress_duplicate_masks

    mask = np.ones((5, 5), dtype=bool)
    candidates = [
        {"mask": mask, "area": 25, "row": {"item_name": name, "object_id": str(index), "sam_score": 0.9, "item_confidence": 0.8}}
        for index, name in enumerate(("stroller", "stroller frame", "stroller frame"), start=1)
    ]
    kept = suppress_duplicate_masks(candidates)
    assert [candidate["row"]["item_name"] for candidate in kept] == ["stroller", "stroller frame"]
    assert candidates[2]["row"]["sam_status"] == "duplicate_suppressed"
    assert candidates[2]["row"]["sam_duplicate_of"] == "2"
