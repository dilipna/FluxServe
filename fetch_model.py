"""Optional one-time download. Benchmark runs use local files exclusively."""
from pathlib import Path

from baseline import FILES, MODEL, REVISION, digest


def main():
    from huggingface_hub import snapshot_download

    path = Path("models/qwen")
    snapshot_download(MODEL, revision=REVISION, allow_patterns=list(FILES), local_dir=path)
    for name, expected in FILES.items():
        if digest(path / name) != expected:
            raise SystemExit(f"Checksum mismatch for {name}")
    print(f"Verified {MODEL} at {path}")


if __name__ == "__main__":
    main()
