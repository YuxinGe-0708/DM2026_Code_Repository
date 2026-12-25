"""Extract frozen DINOv2 features directly from the course ZIP archives."""

import argparse
import hashlib
import io
from pathlib import Path
import shutil
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import onnxruntime as ort
from PIL import Image


ARCHIVES = {"cluster": "Cluster.zip", "anomaly": "Image_Anomaly_Detection.zip"}
REVISION = "08c606e3123472a388efa59181b677d428f69bbd"
MODEL_URL = (
    "https://huggingface.co/onnx-community/dinov2-small-ONNX/"
    f"resolve/{REVISION}/onnx/model.onnx"
)
MODEL_SHA256 = "6266c3cd72db6953cecdcbfeab9422a9f783d96f1a4e296ba70ffbac43b54a18"
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def image_names(archive, task):
    root = "Cluster/dataset/" if task == "cluster" else "Image_Anomaly_Detection/"
    return sorted(
        name for name in archive.namelist()
        if name.startswith(root) and name.lower().endswith(".png")
    )


def prepare_archives(source, work):
    if source.is_dir():
        return {key: source / filename for key, filename in ARCHIVES.items()}
    destination = work / "data"
    destination.mkdir(exist_ok=True)
    with ZipFile(source) as archive:
        paths = {}
        for key, filename in ARCHIVES.items():
            member, = [name for name in archive.namelist() if name.rsplit("/", 1)[-1] == filename]
            path = destination / filename
            with archive.open(member) as stream, path.open("wb") as output:
                shutil.copyfileobj(stream, output, length=4 * 1024 * 1024)
            paths[key] = path
    return paths


def file_sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def open_model(path, threads):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        downloaded = path.with_suffix(".download")
        with urlopen(MODEL_URL, timeout=120) as response, downloaded.open("wb") as output:
            shutil.copyfileobj(response, output)
        if file_sha256(downloaded) != MODEL_SHA256:
            raise ValueError("Downloaded model SHA-256 mismatch")
        downloaded.replace(path)
    if file_sha256(path) != MODEL_SHA256:
        raise ValueError(f"Model SHA-256 mismatch: {path}")
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def extract_features(session, archive_path, task, output_path, batch_size):
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    with ZipFile(archive_path) as archive:
        names = image_names(archive, task)
        if not names:
            raise ValueError(f"No images found in {archive_path}")
        vectors, small_images, patch_batches, hashes = [], [], [], []
        for start in range(0, len(names), batch_size):
            images = []
            for name in names[start:start + batch_size]:
                with Image.open(io.BytesIO(archive.read(name))) as image:
                    rgb = image.convert("RGB")
                    identity = f"{rgb.width}x{rgb.height}:".encode() + rgb.tobytes()
                    hashes.append(hashlib.sha256(identity).hexdigest())
                    resized = rgb.resize((224, 224), Image.Resampling.BICUBIC)
                    images.append(np.asarray(resized))
                    small_images.append(np.asarray(resized.resize(
                        (64, 64), Image.Resampling.BILINEAR,
                    )))
            pixels = (np.stack(images).astype(np.float32) / 255 - MEAN) / STD
            pixels = np.ascontiguousarray(pixels.transpose(0, 3, 1, 2))
            tokens, = session.run(["last_hidden_state"], {"pixel_values": pixels})
            if tokens.shape[1:] != (257, 384):
                raise ValueError(f"Unexpected DINOv2 token shape: {tokens.shape}")
            vectors.append(tokens[:, 0, :].copy())
            if task == "anomaly":
                patch_batches.append(tokens[:, 1:, :].astype(np.float16))
            if start == 0 or (start // batch_size + 1) % 10 == 0:
                print(f"{task}: {min(start + batch_size, len(names))}/{len(names)} images", flush=True)
    arrays = {
        "names": np.asarray(names),
        "rgb": np.stack(small_images),
        "cls": np.concatenate(vectors),
        "hashes": np.asarray(hashes),
        "archive_sha256": file_sha256(archive_path),
    }
    if patch_batches:
        arrays["patches"] = np.concatenate(patch_batches)
    np.savez(output_path, **arrays)
    print(f"{task}: saved {len(names)} images to {output_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Outer course ZIP or folder with both inner ZIPs")
    parser.add_argument("--work", type=Path, default=Path("work"))
    parser.add_argument("--model", type=Path, help="Optional local copy of the verified ONNX model")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    archives = prepare_archives(args.data, args.work)
    model = open_model(args.model or args.work / "dinov2-small.onnx", args.threads)
    for task, path in archives.items():
        extract_features(model, path, task, args.work / f"{task}.npz", args.batch_size)


if __name__ == "__main__":
    main()
