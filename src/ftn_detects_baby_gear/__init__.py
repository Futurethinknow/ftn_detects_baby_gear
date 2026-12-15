"""ftn_detects_baby_gear —baby gear image pipeline.

Qwen3-VL item detection, SAM3 text-only instance segmentation, Qwen3-VL
item attributes, dual colour extraction (glossy k-means / matte JCh
histograms with neon, metallic, true-black and true-white interceptors) and a
Qwen3-VL spatial colour validation pass.

Ported from ``ftn-image-pipelines/colabs/Baby_Gear_Qwen-11/11.ipynb``.
"""

__version__ = "0.1.0"
