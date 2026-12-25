"""Fit the two tasks and export reproducible metrics, predictions and figures."""

import argparse
from collections import Counter
import csv
import json
import platform
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
import sklearn
from scipy.optimize import linear_sum_assignment
from skimage.color import rgb2gray
from skimage.feature import hog
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score, average_precision_score, confusion_matrix, f1_score,
    normalized_mutual_info_score, precision_score, recall_score,
    roc_auc_score, roc_curve, silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from features import ARCHIVES, MODEL_SHA256, file_sha256


SEED = 2026
GROUPS = ("hazelnut", "zipper")
FIGURE_COLORS = ("#67788b", "#1671a4", "#d27c36")


def read_labels(path, member):
    with ZipFile(path) as archive:
        return json.loads(archive.read(member))


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def hand_features(images):
    features = []
    for image in images:
        hist = np.concatenate([
            np.bincount(channel.ravel() // 16, minlength=16)
            for channel in image.transpose(2, 0, 1)
        ]) / (64 * 64)
        gradient = hog(
            rgb2gray(image), orientations=9, pixels_per_cell=(8, 8),
            cells_per_block=(2, 2), block_norm="L2-Hys",
        )
        features.append(np.concatenate([normalize([hist])[0], normalize([gradient])[0]]))
    return normalize(np.asarray(features))


def plot_clusters(matrix, categories, output):
    fig, ax = plt.subplots(figsize=(3.21, 2.53), layout="constrained")
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(len(categories)), categories, rotation=35, ha="right")
    ax.set_yticks(range(len(categories)), categories)
    ax.set_xlabel("Cluster (matched for evaluation)")
    ax.set_ylabel("True category")
    for (row, col), count in np.ndenumerate(matrix):
        ax.text(col, row, str(count), ha="center", va="center",
                color="white" if count > 50 else "#1d3044")
    fig.savefig(output, transparent=False)
    plt.close(fig)


def evaluate_cluster(features, archive, output):
    deep = normalize(PCA(n_components=64, svd_solver="full").fit_transform(
        normalize(features["cls"]),
    ))
    hand = hand_features(features["rgb"])
    spaces = {"HOG+RGB / K-means": hand, "DINOv2 / K-means": deep, "DINOv2 / Ward": deep}
    partitions = {
        name: (
            AgglomerativeClustering(n_clusters=6, linkage="ward").fit_predict(space)
            if name.endswith("Ward")
            else KMeans(n_clusters=6, n_init=50, random_state=SEED).fit_predict(space)
        )
        for name, space in spaces.items()
    }

    labels = read_labels(archive, "Cluster/cluster_labels.json")
    names = [PurePosixPath(name).name for name in features["names"]]
    if set(names) != set(labels) or len(names) != len(labels):
        raise ValueError("Cluster labels do not match the images")
    categories, truth = np.unique([labels[name] for name in names], return_inverse=True)
    metrics, matrices, mapped_labels = {}, {}, {}
    for name, prediction in partitions.items():
        matrix = confusion_matrix(truth, prediction, labels=np.arange(6))
        rows, cols = linear_sum_assignment(-matrix)
        mapping = dict(zip(cols, rows))
        mapped = np.array([mapping[value] for value in prediction])
        metrics[name] = {
            "ari": adjusted_rand_score(truth, prediction),
            "nmi": normalized_mutual_info_score(truth, prediction),
            "acc": float(np.mean(truth == mapped)),
            "silhouette": silhouette_score(spaces[name], prediction),
        }
        matrices[name] = matrix[:, cols].tolist()
        mapped_labels[name] = categories[mapped]
    main = "DINOv2 / K-means"
    plot_clusters(np.asarray(matrices[main]), categories, output / "cluster-confusion.pdf")
    write_csv(output / "task1_predictions.csv",
              ("image", "true_category", *partitions, "dino_kmeans_matched_category"),
              zip(names, categories[truth], *partitions.values(), mapped_labels[main]))
    return {"counts": dict(Counter(str(x) for x in categories[truth])),
            "metrics": metrics, "confusion": matrices,
            "category_order": categories.tolist()}


def patch_scores(ref_patches, query_patches):
    ref_flat = ref_patches.reshape(-1, ref_patches.shape[-1])
    indices = np.random.default_rng(SEED).choice(len(ref_flat), size=4096, replace=False)
    reference = normalize(ref_flat[indices].astype(np.float32))
    scores = []
    for image in query_patches:
        distances = 1 - (normalize(image.astype(np.float32)) @ reference.T).max(axis=1)
        count = 13
        scores.append(float(np.partition(distances, -count)[-count:].mean()))
    return np.asarray(scores)


def score_anomaly(features):
    paths = [PurePosixPath(name).parts[1:] for name in features["names"]]
    hashes = features["hashes"]
    hand = hand_features(features["rgb"])
    deep = normalize(features["cls"])
    patches = features["patches"]
    results = {}
    for group in GROUPS:
        good = np.array([i for i, p in enumerate(paths) if p[:3] == (group, "train", "good")])
        bad = np.array([i for i, p in enumerate(paths) if p[:3] == (group, "train", "bad")])
        test = np.array([i for i, p in enumerate(paths) if p[:2] == (group, "test")])
        train = np.r_[good, bad]
        overlap = set(hashes[train]) & set(hashes[test])
        if overlap:
            raise ValueError(f"{group}: found {len(overlap)} exact train/test duplicates")
        train_labels = np.r_[np.zeros(len(good), dtype=int), np.ones(len(bad), dtype=int)]
        predictions = {}
        for name, vectors in (("HOG+RGB / SVM", hand), ("DINOv2 / SVM", deep)):
            model = LinearSVC(C=1, class_weight="balanced", dual=False, random_state=SEED)
            model.fit(vectors[train], train_labels)
            predictions[name] = model.decision_function(vectors[test]), 0.0
        bank, validation = train_test_split(good, test_size=0.2, random_state=SEED)
        scores = patch_scores(patches[bank], patches[np.r_[validation, test]])
        threshold = float(np.quantile(scores[:len(validation)], 0.95))
        predictions["DINOv2 / Patch NN"] = scores[len(validation):], threshold
        results[group] = {
            "paths": ["/".join(paths[i]) for i in test], "predictions": predictions,
            "train_good": len(good), "train_bad": len(bad),
            "bank_good": len(bank), "validation_good": len(validation),
        }
    return results


def compute_detection_metrics(truth, scores, threshold):
    predicted = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(truth, predicted, labels=[0, 1]).ravel()
    return {
        "auc": roc_auc_score(truth, scores), "ap": average_precision_score(truth, scores),
        "precision": precision_score(truth, predicted, zero_division=0),
        "recall": recall_score(truth, predicted), "f1": f1_score(truth, predicted),
        "threshold": threshold, "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def evaluate_anomaly(features, archive, output):
    scored = score_anomaly(features)
    labels = read_labels(archive, "Image_Anomaly_Detection/image_anomaly_labels.json")
    if set(labels) != {path for group in scored.values() for path in group["paths"]}:
        raise ValueError("Anomaly labels do not match the test images")
    rows, results = [], {}
    fig, axes = plt.subplots(1, 2, figsize=(6.49, 2.36), layout="constrained", sharey=True)
    for ax, (group, info) in zip(axes, scored.items()):
        paths = info.pop("paths")
        predictions = info.pop("predictions")
        truth = np.array([int(labels[path]["label"] == "bad") for path in paths])
        info["test_bad"] = int(truth.sum())
        info["test_good"] = len(truth) - info["test_bad"]
        info["metrics"] = {}
        for color, (name, (scores, threshold)) in zip(FIGURE_COLORS, predictions.items()):
            metric = compute_detection_metrics(truth, scores, threshold)
            info["metrics"][name] = metric
            x, y, _ = roc_curve(truth, scores)
            ax.plot(x, y, color=color, linewidth=1.2, label=f"{name} ({metric['auc']:.3f})")
        ax.plot([0, 1], [0, 1], color="#b6bcc3", linestyle="--", linewidth=0.7)
        ax.set(xlabel="False positive rate", title=group, xlim=(0, 1), ylim=(0, 1.025))
        ax.legend(loc="lower right", frameon=False)
        columns = [values for scores, threshold in predictions.values()
                   for values in (scores, (scores >= threshold).astype(int))]
        rows.extend(zip(paths, truth, *columns))
        results[group] = info
    axes[0].set_ylabel("True positive rate")
    fig.savefig(output / "anomaly-roc.pdf")
    plt.close(fig)
    write_csv(output / "task2_predictions.csv",
              ("image", "true_label", "hog_svm_score", "hog_svm_prediction",
               "dino_svm_score", "dino_svm_prediction", "patch_nn_score", "patch_nn_prediction"), rows)
    results["macro"] = {
        name: {metric: float(np.mean([results[group]["metrics"][name][metric] for group in GROUPS]))
               for metric in ("auc", "ap", "precision", "recall", "f1")}
        for name in results[GROUPS[0]]["metrics"]
    }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Folder with both inner ZIPs")
    parser.add_argument("--work", type=Path, default=Path("work"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "serif", "font.size": 7.5})
    metrics = {"environment": {"python": platform.python_version(), "numpy": np.__version__,
                               "scipy": scipy.__version__, "scikit-learn": sklearn.__version__},
               "model_sha256": MODEL_SHA256}
    for task, evaluate in (("cluster", evaluate_cluster), ("anomaly", evaluate_anomaly)):
        archive = args.data / ARCHIVES[task]
        with np.load(args.work / f"{task}.npz", allow_pickle=False) as features:
            if str(features["archive_sha256"]) != file_sha256(archive):
                raise ValueError(f"Cached {task} features do not match {archive}")
            with threadpool_limits(limits=4):
                metrics[task] = evaluate(features, archive, args.out)
        print(f"Completed {task}", flush=True)
    with (args.out / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)


if __name__ == "__main__":
    main()
