import argparse
import os
from pathlib import Path
import tarfile
import requests


DEFAULT_FILENAME = "v1.0-mini.tgz"


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, allow_redirects=True) as r:
        r.raise_for_status()
        with dest.open("wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)


def extract_tgz(tgz_path: Path, dest_dir: Path) -> None:
    # Quick sanity check for gzip header (1F 8B)
    with tgz_path.open("rb") as f:
        magic = f.read(2)
    if magic != b"\x1f\x8b":
        raise RuntimeError(
            f"{tgz_path} does not appear to be a valid .tgz. The nuScenes site may require login; please download manually from https://www.nuscenes.org/download and place v1.0-mini.tgz in {dest_dir}."
        )
    with tarfile.open(tgz_path, "r:gz") as tar:
        tar.extractall(path=dest_dir)


def verify_layout(dataroot: Path) -> bool:
    required = [
        dataroot / "samples",
        dataroot / "sweeps",
        dataroot / "v1.0-mini",
        dataroot / "v1.0-mini" / "scene.json",
    ]
    return all(p.exists() for p in required)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download nuScenes mini dataset")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--url", type=str, default="", help="Signed direct URL to v1.0-mini.tgz from nuScenes downloads page")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Accept URL from flag or env variable
    url = args.url or os.environ.get("NUSCENES_MINI_URL", "").strip()
    tgz_path = output_dir / DEFAULT_FILENAME

    if url:
        print(f"Downloading {url} -> {tgz_path}")
        download_file(url, tgz_path)
    else:
        if tgz_path.exists():
            print(f"Using existing archive: {tgz_path}")
        else:
            print(
                "No URL provided and no archive found. Set --url with your signed nuScenes mini link or set NUSCENES_MINI_URL env var."
            )
            print("You can obtain a signed URL after logging in at: https://www.nuscenes.org/download")
            return

    print(f"Extracting {tgz_path} to {output_dir}")
    try:
        extract_tgz(tgz_path, output_dir)
    except Exception as e:
        print(f"Extraction failed: {e}")
        print(
            "nuScenes downloads require a registered account. Please manually download 'v1.0-mini.tgz' from https://www.nuscenes.org/download, then place it in the output directory and re-run this script."
        )
        return

    if verify_layout(output_dir):
        print("nuScenes mini verified at:", output_dir)
        print("Use this as --dataset-dir for the pipeline (parent dir containing v1.0-mini, samples, sweeps).")
    else:
        print("Extraction completed but expected folders/files are missing. Ensure the archive is intact and try again.")

    print("Done.")


if __name__ == "__main__":
    main()


