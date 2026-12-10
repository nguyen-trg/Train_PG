#!/usr/bin/env python3
"""Download and verify the pinned Qwen3.5 snapshot in the local project."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from privacy_gateway.core import sha256, write_json

CONFIG = ROOT / "configs/local-qwen35-v6.json"
REQUIRED = ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors.index.json")


def files_and_hashes(folder):
    missing = [name for name in REQUIRED if not (folder / name).is_file()]
    weights = sorted(folder.glob("*.safetensors"))
    if missing or not weights:
        raise RuntimeError(f"Incomplete model snapshot: missing {missing}; safetensors={len(weights)}")
    if any(not p.stat().st_size for p in weights):
        raise RuntimeError("Empty model weight file")
    return {p.name: sha256(p) for p in sorted(folder.iterdir()) if p.is_file() and p.name != "local-model-manifest.json"}


def verify(folder, cfg):
    path = folder / "local-model-manifest.json"
    if not path.is_file():
        raise RuntimeError("Local model manifest missing; run download_qwen35.py first")
    manifest = json.loads(path.read_text())
    if (manifest.get("model_id") != cfg["model_id"] or manifest.get("model_revision") != cfg["model_revision"]
            or manifest.get("license") != cfg["license_expected"]):
        raise RuntimeError("Model identity, revision, or license mismatch")
    hashes = files_and_hashes(folder)
    if hashes != manifest.get("file_sha256"):
        raise RuntimeError("Local model files do not match the pinned download manifest")
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()
    cfg = json.loads(CONFIG.read_text())
    folder = ROOT / cfg["model_path"]
    if args.verify_only:
        manifest = verify(folder, cfg)
    else:
        from huggingface_hub import HfApi, snapshot_download
        info = HfApi().model_info(cfg["model_id"], revision=cfg["model_revision"], files_metadata=True)
        license_name = info.cardData.get("license") if info.cardData else None
        if info.sha != cfg["model_revision"] or license_name != cfg["license_expected"]:
            raise RuntimeError("Hugging Face revision/license mismatch")
        snapshot_download(repo_id=cfg["model_id"], revision=cfg["model_revision"], local_dir=folder)
        hashes = files_and_hashes(folder)
        for item in info.siblings:
            lfs = getattr(item, "lfs", None)
            if lfs and item.rfilename in hashes and hashes[item.rfilename] != lfs.get("sha256"):
                raise RuntimeError(f"Downloaded LFS file has wrong SHA-256: {item.rfilename}")
        manifest = {"model_id": cfg["model_id"], "model_revision": info.sha, "license": license_name,
                    "file_sha256": hashes, "source": f"https://huggingface.co/{cfg['model_id']}/tree/{info.sha}"}
        write_json(folder / "local-model-manifest.json", manifest)
        verify(folder, cfg)
    print(json.dumps({"verified": True, "model_id": manifest["model_id"],
                      "revision": manifest["model_revision"], "path": str(folder),
                      "weight_bytes": sum((folder / name).stat().st_size for name in manifest["file_sha256"] if name.endswith(".safetensors"))}))


if __name__ == "__main__":
    main()
