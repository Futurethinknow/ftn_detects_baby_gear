"""End-to-end orchestration of thebaby gear pipeline.

Stages (in order) and the CSVs they write under ``cfg.output_root``:

Stages write object_detections.csv, sam3_item_results.csv, image_results.csv,
baby_gear_items.csv and final_results.csv under cfg.output_root. Color extraction
and validation remain opt-inbaby gear stages.

Every stage reads its input from the previous stage's CSV when it is not
already in memory, so a run can be resumed with ``--from-stage``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from .qwen import QwenVL
    from .sam3_segmentation import Sam3Runner

import pandas as pd

from .config import BabyGearConfig
from .utils import ensure_output_dirs, list_image_paths, reset_output_dirs

logger = logging.getLogger(__name__)

STAGES: List[str] = ["detect", "segment", "attributes", "colors", "validate", "report"]


@dataclass
class PipelineState:
    items_df: Optional[pd.DataFrame] = None
    image_df: Optional[pd.DataFrame] = None
    baby_gear_df: Optional[pd.DataFrame] = None
    stages_run: List[str] = field(default_factory=list)


class BabyGearPipeline:
    def __init__(self, cfg: BabyGearConfig, qwen: Optional[QwenVL] = None, sam3: Optional[Sam3Runner] = None) -> None:
        """``qwen`` / ``sam3`` may be pre-loaded models shared across batches (worker mode)."""
        self.cfg = cfg
        self._qwen = qwen
        self._sam3 = sam3
        self.state = PipelineState()

    # ── Lazy models ──────────────────────────────────────────────────────────
    @property
    def qwen(self) -> QwenVL:
        if self._qwen is None:
            from .qwen import QwenVL

            self._qwen = QwenVL(self.cfg).load()
        return self._qwen

    @property
    def sam3(self) -> Sam3Runner:
        if self._sam3 is None:
            from .sam3_segmentation import Sam3Runner

            self._sam3 = Sam3Runner(self.cfg).load()
        return self._sam3

    # ── CSV helpers ──────────────────────────────────────────────────────────
    def _read_csv(self, path: Path, what: str) -> pd.DataFrame:
        if not path.exists():
            raise FileNotFoundError(f"{what} not found at {path}; run the earlier stage first.")
        logger.info("Loading %s from %s", what, path)
        return pd.read_csv(path)

    def _items(self) -> pd.DataFrame:
        if self.state.items_df is None:
            self.state.items_df = self._read_csv(self.cfg.sam3_results_csv, "SAM3 items")
        return self.state.items_df

    def _images(self) -> pd.DataFrame:
        if self.state.image_df is None:
            self.state.image_df = self._read_csv(self.cfg.image_results_csv, "image results")
        return self.state.image_df

    def _baby_gear(self) -> pd.DataFrame:
        if self.state.baby_gear_df is None:
            self.state.baby_gear_df = self._read_csv(self.cfg.baby_gear_items_csv, "baby gear results")
        return self.state.baby_gear_df

    # ── Stages ───────────────────────────────────────────────────────────────
    def detect(self) -> None:
        from .detection import detect_baby_gear_items

        cfg = self.cfg

        image_paths = list_image_paths(cfg.input_dir)
        if cfg.max_images is not None:
            image_paths = image_paths[: cfg.max_images]
        if not image_paths:
            raise FileNotFoundError(f"No supported images found in {cfg.input_dir}")
        logger.info("Found %d images under %s", len(image_paths), cfg.input_dir)

        reset_output_dirs(cfg)
        items_df, image_df = detect_baby_gear_items(self.qwen, image_paths, cfg)
        items_df.to_csv(cfg.object_detections_csv, index=False)

        items_df.to_csv(cfg.sam3_results_csv, index=False)
        image_df.to_csv(cfg.image_results_csv, index=False)

        self.state.items_df = items_df
        self.state.image_df = image_df

    def segment(self) -> None:
        from .sam3_segmentation import run_sam3_cutouts, successful_cutouts

        ensure_output_dirs(self.cfg)
        items_df = self._read_csv(self.cfg.object_detections_csv, "baby gear detections")
        self.state.items_df = run_sam3_cutouts(items_df, self.sam3, self.cfg, csv_path=self.cfg.sam3_results_csv) if not items_df.empty else items_df.copy()
        self.state.items_df.to_csv(self.cfg.sam3_results_csv, index=False)
        image_df = self._images().copy()
        counts = successful_cutouts(self.state.items_df).groupby("image_path").size()
        duplicates = self.state.items_df.loc[self.state.items_df["sam_status"].eq("duplicate_suppressed")].groupby("image_path").size()
        image_df["sam_objects_segmented"] = image_df["image_path"].map(counts).fillna(0).astype(int)
        image_df["sam_duplicates_removed"] = image_df["image_path"].map(duplicates).fillna(0).astype(int)
        image_df.to_csv(self.cfg.image_results_csv, index=False)
        self.state.image_df = image_df

    def attributes(self) -> None:
        from .baby_gear_attributes import process_baby_gear_df_with_qwen
        from .harmonization import harmonize_qwen_results
        from .sam3_segmentation import successful_cutouts

        cfg = self.cfg
        baby_gear_df = successful_cutouts(self._items())
        logger.info("Analyzing %dbaby gear cutouts with Qwen...", len(baby_gear_df))

        self.state.baby_gear_df = process_baby_gear_df_with_qwen(
            baby_gear_df,
            self.qwen if not baby_gear_df.empty else self._qwen,
            csv_path=cfg.baby_gear_items_csv,
            batch_size=cfg.qwen_batch_size,
            max_new_tokens=cfg.qwen_baby_gear_max_new_tokens,
            cutout_min_size=cfg.qwen_cutout_min_size,
            cutout_max_size=cfg.qwen_cutout_max_size,
        )
        self.state.baby_gear_df = harmonize_qwen_results(self.state.baby_gear_df)
        self.state.baby_gear_df.to_csv(cfg.baby_gear_items_csv, index=False)
        self.state.baby_gear_df.to_csv(cfg.final_results_csv, index=False)

    def colors(self) -> None:
        from .color_extraction import extract_colors_for_df

        self.state.baby_gear_df = extract_colors_for_df(
            self._baby_gear(), csv_path=self.cfg.baby_gear_items_csv,
            reference_dir=self.cfg.output_root / "color_references",
        )
        self.state.baby_gear_df.to_csv(self.cfg.output_root / "final_results_with_color.csv", index=False)
        self.state.baby_gear_df.to_csv(self.cfg.final_results_csv, index=False)

    def validate(self) -> None:
        from .color_validation import process_colors_with_qwen

        cfg = self.cfg
        if not cfg.run_color_validation:
            logger.info("Colour validation disabled (BABY_GEAR_COLOR_VALIDATION=false); skipping.")
            return

        color_check = None
        if cfg.color_validator != "qwen":
            from .color_check.model import ColorCheck

            color_check = ColorCheck.load(cfg.color_check_model)
            logger.info("CPU color check %s loaded (mode %s).", color_check.version, cfg.color_validator)

        baby_gear_df = self._baby_gear()
        logger.info("Validating extracted colors with spatial evidence for %dbaby gear items...", len(baby_gear_df))
        self.state.baby_gear_df = process_colors_with_qwen(
            baby_gear_df,
            self.qwen,
            csv_path=cfg.baby_gear_items_csv,
            batch_size=cfg.qwen_batch_size,
            max_new_tokens=cfg.qwen_color_validation_max_new_tokens,
            with_reasons=cfg.qwen_color_validation_reasons,
            evidence_dir=cfg.evidence_dir,
            color_check=color_check,
            color_check_only=cfg.color_validator == "model",
            source_pixel_limits=(cfg.qwen_cutout_min_size ** 2, cfg.qwen_cutout_max_size ** 2),
        )
        self.state.baby_gear_df.to_csv(cfg.output_root / "final_results_with_validated_color.csv", index=False)
        self.state.baby_gear_df.to_csv(cfg.final_results_csv, index=False)
        if "qwen_color_validation_status" in self.state.baby_gear_df.columns:
            logger.info(
                "Colour validation status:\n%s",
                self.state.baby_gear_df["qwen_color_validation_status"].value_counts(dropna=False).to_string(),
            )


    def report(self) -> None:
        from .report import write_color_review_html, write_detection_gallery_html

        cfg = self.cfg
        if not cfg.write_reports:
            logger.info("Reports disabled (BABY_GEAR_WRITE_REPORTS=false); skipping.")
            return

        baby_gear_df: Optional[pd.DataFrame]
        try:
            baby_gear_df = self._baby_gear()
        except FileNotFoundError:
            baby_gear_df = None

        write_detection_gallery_html(self._images(), self._items(), baby_gear_df, cfg.report_dir / "detections.html")
        if baby_gear_df is not None and "extracted_color_results" in baby_gear_df.columns:
            write_color_review_html(baby_gear_df, cfg.report_dir / "color_review.html")

    # ── Driver ───────────────────────────────────────────────────────────────
    def run(self, from_stage: str = "detect", to_stage: Optional[str] = None) -> PipelineState:
        colors_requested = (
            self.cfg.run_color_extraction
            or self.cfg.run_color_validation
            or from_stage in ("colors", "validate")
            or to_stage in ("colors", "validate")
        )
        if to_stage is None:
            to_stage = "report"
        if from_stage not in STAGES or to_stage not in STAGES:
            raise ValueError(f"Stages must be one of {STAGES}")
        start, end = STAGES.index(from_stage), STAGES.index(to_stage)
        if start > end:
            raise ValueError("--from-stage must come before --to-stage")

        logger.info("Configuration:\n%s", self.cfg.describe())
        for stage in STAGES[start : end + 1]:
            if stage == "colors" and not colors_requested:
                continue
            if stage == "validate" and not self.cfg.run_color_validation:
                continue
            if stage == "report" and not self.cfg.write_reports:
                continue
            logger.info("━━━ Stage: %s ━━━", stage)
            getattr(self, stage)()
            self.state.stages_run.append(stage)

        logger.info("Done. Stages run: %s", ", ".join(self.state.stages_run))
        return self.state


def run_pipeline(cfg: BabyGearConfig, from_stage: str = "detect", to_stage: Optional[str] = None) -> PipelineState:
    return BabyGearPipeline(cfg).run(from_stage=from_stage, to_stage=to_stage)
