"""Qwen baby gear attributes using the notebook's strict 15-value JSON array."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from PIL import Image, ImageDraw
from tqdm import tqdm
import numpy as np

from .config import BABY_GEAR_LABELS
from .qwen import GenerationResult, QwenVL, confidence_from_text_span, generate_batch_with_fallback
from .utils import load_rgb_image

QWEN_BABY_GEAR_COLUMNS = [
    "qwen_label", "qwen_label_confidence", "qwen_color", "qwen_color_confidence",
    "qwen_color_type", "qwen_color_type_confidence", "qwen_material", "qwen_material_confidence",
    "qwen_material_type", "qwen_material_type_confidence", "qwen_pattern_type", "qwen_pattern_type_confidence",
    "qwen_pattern", "qwen_pattern_confidence", "qwen_texture", "qwen_texture_confidence",
    "qwen_shape", "qwen_shape_confidence", "qwen_metallic_type", "qwen_metallic_type_confidence",
    "qwen_is_neon_raw", "qwen_is_neon", "qwen_neon_confidence",
    "qwen_is_metallic_raw", "qwen_is_metallic", "qwen_metallic_confidence",
    "qwen_is_transparent_raw", "qwen_is_transparent", "qwen_transparent_confidence",
    "qwen_is_translucent_raw", "qwen_is_translucent", "qwen_translucent_confidence",
    "qwen_optical_type", "qwen_optical_type_confidence", "qwen_material_tint",
    "qwen_material_tint_confidence", "qwen_background_visible_through", "qwen_background_visible_through_confidence",
    "qwen_status", "qwen_model_id", "qwen_raw_response", "qwen_error",
]
BOOLEAN_FIELDS = ["neon", "metallic", "transparent", "translucent"]
BABY_FIELDS = (
    "label", "color", "color_type", "material", "material_type", "is_neon", "is_metallic",
    "metallic_type", "optical_type", "material_tint", "background_visible_through",
    "pattern_type", "pattern", "texture", "shape",
)
BABY_OPTICAL_ENUMS = {
    "optical_type": ("opaque", "translucent", "transparent", "mixed", "uncertain"),
    "material_tint": ("colorless", "tinted", "uncertain"),
    "background_visible_through": ("yes", "no", "uncertain"),
}
BABY_BOOLEAN_FIELDS = {"is_neon", "is_metallic"}
BABY_ITEM_SCHEMA = {
    "type": "array",
    "prefixItems": [
        {"type": "boolean"} if field in BABY_BOOLEAN_FIELDS
        else {"type": "string", "enum": list(BABY_OPTICAL_ENUMS[field])} if field in BABY_OPTICAL_ENUMS
        else {"type": "string", "minLength": 1}
        for field in BABY_FIELDS
    ],
    "minItems": len(BABY_FIELDS), "maxItems": len(BABY_FIELDS), "items": False,
}
QWEN_STATUS_OK = "ok"
QWEN_STATUS_MISSING_CUTOUT = "missing_cutout"
QWEN_STATUS_ERROR = "qwen_error"

BABY_EXAMPLE = json.dumps(["stroller frame", "silver", "metallic", "metal", "brushed", False, True, "silver", "opaque", "uncertain", "no", "solid", "solid", "smooth", "tubular"], separators=(",", ":"))


def load_target_source(row):
    source = load_rgb_image(str(row["image_path"]))
    with Image.open(str(row["mask_path"])) as opened:
        mask = np.asarray(opened.convert("L")) > 127
    if mask.shape != (source.height, source.width):
        raise ValueError("Source image and object mask dimensions do not match")

    ys, xs = np.where(mask)
    if not len(xs):
        raise ValueError("The object mask is empty")

    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    padding = max(4, int(0.03 * max(x2 - x1, y2 - y1)))
    box = (
        max(0, x1 - padding), max(0, y1 - padding),
        min(source.width, x2 + padding), min(source.height, y2 + padding),
    )
    target, scene = source.crop(box), source.copy()
    scene.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    sx, sy = scene.width / source.width, scene.height / source.height
    ImageDraw.Draw(scene).rectangle(
        (x1 * sx, y1 * sy, (x2 - 1) * sx, (y2 - 1) * sy),
        outline=(255, 215, 0), width=3,
    )
    source.close()
    return target, scene


def prepare_source_for_qwen(row, max_size: int = 448) -> list[Image.Image]:
    target, scene = load_target_source(row)
    target.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    scene.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    return [scene, target]


def build_qwen_baby_gear_prompt(row):
    detected_item = str(row.get("item_name", "unknown")).strip()

    return f"""
<Task>
Act as a visual analyst specializing in baby gear products and their components.
Image 1 shows the original scene with the target marked by a yellow bounding box.
Image 2 shows an unaltered crop of the target with its original surroundings.
Analyze only the marked target. Use the scene to distinguish the material from contents, background, skin, and reflections.
The yellow box is an annotation, not part of the product.
</Task>

<Context>
  The first detection stage classified this candidate as: {detected_item}
  Identify and describe the candidate product or component. For a part candidate, describe that part rather than the complete product. Base your answers strictly on visual evidence.
  Do not assume that it is a valid baby product.
  If the object's identity cannot be established reliably, use "unknown" for label.
  Describe only attributes supported by visible evidence.
</Context>

<Rules>
  <General_Guidelines>
    - VOCABULARY: Use concise baby product terms supported by visible evidence. Do not infer chemical composition, organic certification, waterproofing, or safety properties from appearance.
    - UNKNOWN: Use "unknown" when an attribute cannot be visually inferred. For optical_type, material_tint, and background_visible_through, use "uncertain" instead. Do not guess.
    - LABEL: Use a supported label from {json.dumps(BABY_GEAR_LABELS)}, or "unknown" when identity cannot be established. Preserve component identity; do not rename car seat upholstery as a complete car seat.
  </General_Guidelines>

  <Visual_Attributes>
    - COLOR & COLOR_TYPE: `color` describes the target's own dominant material or component color, excluding contents, transmitted background, shadows, and reflections. Use "colorless" for a visibly clear, untinted target without a dominant colored component, or "unknown" when its own color cannot be established. `color_type` describes its behavior (solid, metallic, multicolor, gradient, pastel, dark, light, neutral, patterned).
    - MATERIAL & MATERIAL_TYPE: `material` is the dominant visible material of the target product or component, such as fabric, plastic, metal, mesh, rubber, foam, wood, or silicone. Prefer broad supported terms over guessing fiber or alloy composition. `material_type` describes construction or finish, such as woven, knit, padded, smooth, matte, glossy, or brushed.
    - METALLIC_TYPE: The visible metal color (silver, yellow gold, rose gold, bronze, gunmetal, unknown).
    - TEXTURE: `texture` captures the visible surface finish (e.g., matte, glossy), 3D manipulation (e.g., quilted, pleated, ribbed), or volume (e.g., furry, velvety). Use "unknown" if lighting or resolution obscures the surface details.
    - SHAPE: Describe the overall physical form of the detected object (e.g., cylindrical, spherical, rectangular, crescent, oval, contoured, irregular). Output 'no shape' if the form is not evident, or 'unknown' if you are unsure. Do not describe patterns, bounding boxes, or surrounding surfaces.
  </Visual_Attributes>

  <Pattern_Rules>
    - PATTERN & PATTERN_TYPE: `pattern` is the broad family (solid, stripe, geometric, floral, animal print, character, etc.). `pattern_type` is the specific print. If the family is clear but the specific design is uncertain, use "unknown" for `pattern_type`. If you cannot distinguish patterned from plain, use "unknown" for both fields; absence of visible detail does not mean solid.
  </Pattern_Rules>

  <Boolean_Flags>
    - STRICT FLAGS: `is_neon` and `is_metallic` MUST be strict booleans.
    - optical_type: Use "opaque" when material blocks transmission; "translucent" when it transmits diffuse light while obscuring underlying details; "transparent" when details are discernible through the material; "mixed" when substantial regions have different optical behavior without a dominant type; or "uncertain" when evidence is insufficient.
    - material_tint: Use "colorless" for visibly untinted transmitting material, "tinted" for its own visible tint including neutral tints, or "uncertain" when unresolved. Use "uncertain" for opaque targets or mixed targets without an assessable transmitting material.
    - background_visible_through: Use "yes" when background or contents are visibly transmitted through the target material, "no" when blocked or obscured, or "uncertain" when unresolved.
    - Transparent material can have its own tint. Colorless does not mean white, gray, black, or low saturation.
    - Evaluate the target separately from contents, background, skin, and reflections. Colors seen through the material do not establish its intrinsic tint.
    - Do not infer optical behavior from material names, brightness, or reflections alone. Ordinary openings between solid components are not material transparency.
    - Preserve the distinction between a complete product and an individually segmented component.
  </Boolean_Flags>
</Rules>

<Output_Format>
Return a flat JSON array of exactly {len(BABY_FIELDS)} elements in this order:
{json.dumps(BABY_FIELDS)}
Use JSON booleans only at is_neon and is_metallic; all other elements must be strings.
Example: {BABY_EXAMPLE}
</Output_Format>
""".strip()


def locate_json_value_span(
    text: str,
    value: str | bool,
    search_start: int,
) -> tuple[Optional[tuple[int, int]], int]:
    literal = json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
    )

    literal_start = text.find(
        literal,
        search_start,
    )

    if literal_start < 0:
        return None, search_start

    literal_end = (
        literal_start
        + len(literal)
    )

    if isinstance(value, str):
        value_start = literal_start + 1
        value_end = literal_end - 1
    else:
        value_start = literal_start
        value_end = literal_end

    return (
        (value_start, value_end),
        literal_end,
    )


def clean_qwen_text(value: Any) -> str:
    value = str(value or "").strip().lower()
    value = re.sub(r"\s+", " ", value)
    return value if value else "unknown"


def default_qwen_baby_gear_result(error: str = "", status: str = QWEN_STATUS_ERROR, model_id: str = "") -> dict[str, Any]:
    result = {column: "" for column in QWEN_BABY_GEAR_COLUMNS}
    for field in BABY_FIELDS:
        if field not in BABY_BOOLEAN_FIELDS:
            result[f"qwen_{field}"] = "uncertain" if field in BABY_OPTICAL_ENUMS else "unknown"
    for column in QWEN_BABY_GEAR_COLUMNS:
        if column.endswith("_confidence"): result[column] = 0.0
    for field in BOOLEAN_FIELDS: result[f"qwen_is_{field}"] = pd.NA
    result.update(qwen_status=status, qwen_model_id=model_id, qwen_error=error)
    return result


def parse_qwen_baby_gear_response(generation_result: GenerationResult, model_id: str = "") -> dict[str, Any]:
    result = default_qwen_baby_gear_result(model_id=model_id)
    if not isinstance(generation_result, dict):
        result["qwen_error"] = "Invalid generation result"
        return result
    raw_text = str(generation_result.get("text", ""))
    token_details = generation_result.get("token_details", [])
    result["qwen_raw_response"] = raw_text
    try:
        if generation_result.get("error"):
            raise ValueError(generation_result["error"])
        payload = json.loads(raw_text)
        if not isinstance(payload, list) or len(payload) != len(BABY_FIELDS):
            raise ValueError(f"Expected a flat JSON array of {len(BABY_FIELDS)} elements")
        parsed = dict(zip(BABY_FIELDS, payload, strict=True))
        for field, value in parsed.items():
            valid = isinstance(value, bool) if field in BABY_BOOLEAN_FIELDS else isinstance(value, str) and bool(value.strip())
            if field in BABY_OPTICAL_ENUMS and value not in BABY_OPTICAL_ENUMS[field]:
                valid = False
            if not valid:
                raise ValueError(f"Invalid value for attribute: {field}")
    except (TypeError, ValueError) as error:
        result["qwen_error"] = str(error)
        return result

    search_cursor = raw_text.find("[")
    for field, value in parsed.items():
        span, search_cursor = locate_json_value_span(raw_text, value, search_cursor)
        confidence_field = field[3:] if field in BABY_BOOLEAN_FIELDS else field
        result[f"qwen_{confidence_field}_confidence"] = confidence_from_text_span(token_details, *(span or (None, None)))
        result[f"qwen_{field}"] = clean_qwen_text(value) if isinstance(value, str) else value
        if isinstance(value, bool):
            result[f"qwen_{field}_raw"] = str(value).lower()

    optical_type = parsed["optical_type"]
    for flag in ("transparent", "translucent"):
        value = optical_type == flag if optical_type in {"opaque", "transparent", "translucent"} else pd.NA
        result[f"qwen_is_{flag}"] = value
        result[f"qwen_is_{flag}_raw"] = "" if value is pd.NA else str(value).lower()

    if not parsed["is_metallic"]:
        result["qwen_metallic_type"] = "unknown"
    if result["qwen_pattern"] in {"none", "no pattern", "plain", "solid color"}:
        result["qwen_pattern"] = "solid"

    result.update({"qwen_status": QWEN_STATUS_OK, "qwen_error": ""})
    return result


def ensure_qwen_baby_gear_columns(df: Optional[pd.DataFrame]) -> pd.DataFrame:
    df = pd.DataFrame() if df is None else df.copy()
    for column, default in default_qwen_baby_gear_result().items():
        if column not in df: df[column] = default
    booleans = [f"qwen_is_{field}" for field in BOOLEAN_FIELDS]
    types = {column: "boolean" if column in booleans else float if column.endswith("_confidence") else object for column in QWEN_BABY_GEAR_COLUMNS}
    return df.astype(types)


def process_baby_gear_df_with_qwen(df: Optional[pd.DataFrame], qwen: Optional[QwenVL], csv_path: Optional[Path] = None, batch_size: int = 8, max_new_tokens: int = 512, cutout_min_size: int = 224, cutout_max_size: int = 448) -> pd.DataFrame:
    if batch_size <= 0: raise ValueError("batch_size must be positive")
    df = ensure_qwen_baby_gear_columns(df)
    df["legacy_name"] = "no equivalent"
    model_id = getattr(qwen, "model_id", "")
    pending = []

    def write_result(index: Any, result: dict[str, Any]) -> None:
        for key, value in result.items(): df.at[index, key] = value

    def flush() -> None:
        if not pending: return
        try:
            results = generate_batch_with_fallback(
                qwen, [entry[1] for entry in pending], [entry[2] for entry in pending],
                max_new_tokens=max_new_tokens, schema=BABY_ITEM_SCHEMA,
                pixel_limits=(cutout_min_size ** 2, cutout_max_size ** 2),
            )
            for (index, _, _), generation in zip(pending, results):
                write_result(index, parse_qwen_baby_gear_response(generation, model_id=model_id))
        finally:
            for _, views, _ in pending:
                for view in views:
                    view.close()
        if csv_path is not None: df.to_csv(csv_path, index=False)
        pending.clear()
    for index, row in tqdm(df.iterrows(), total=len(df), desc="Qwenbaby gear cutouts"):
        value = row.get("cutout_path")
        path = Path(value) if isinstance(value, str) and value.strip() else None
        if path is None or not path.is_file():
            write_result(index, default_qwen_baby_gear_result(f"not found: {value}", QWEN_STATUS_MISSING_CUTOUT, model_id))
            continue
        views = []
        try:
            views = prepare_source_for_qwen(row, cutout_max_size)
            prompt = build_qwen_baby_gear_prompt(row)
        except Exception as error:
            for view in views:
                view.close()
            write_result(index, default_qwen_baby_gear_result(f"{type(error).__name__}: {error}", model_id=model_id))
            continue
        pending.append((index, views, prompt))
        if len(pending) >= batch_size: flush()
    flush()
    if csv_path is not None: df.to_csv(csv_path, index=False)
    return df