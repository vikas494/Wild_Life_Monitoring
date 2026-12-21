"""
Optional standalone script to pre-download AST and BioCLIP backbones
with visible progress bars before running live inference.
"""

from pathlib import Path
import json

BUNDLE_CFG = Path(__file__).resolve().parent / "model_bundle" / "model_config.json"


def main() -> None:
    with open(BUNDLE_CFG, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    print(f"Downloading audio backbone: {cfg['audio_backbone']}...", flush=True)
    from transformers import ASTModel, AutoFeatureExtractor

    AutoFeatureExtractor.from_pretrained(cfg["audio_backbone"])
    ASTModel.from_pretrained(cfg["audio_backbone"])
    print("Audio backbone ready.", flush=True)

    print(f"Downloading image backbone: {cfg['image_backbone']}...", flush=True)
    import open_clip

    open_clip.create_model_and_transforms(cfg["image_backbone"])
    print("Image backbone ready.", flush=True)


if __name__ == "__main__":
    main()
