"""Optimized Task 1 (Clustering) and Task 2 (Anomaly Detection) experiment runner.

Strictly zero test-label leakage:
- Task 1 uses labels only after clustering for external evaluation.
- Task 2 tunes all hyperparameters and decision thresholds strictly via
  training-set Stratified K-Fold OOF (supervised) or Leave-One-Image-Out (normal-only).
"""

from __future__ import annotations

import csv
import json
import math
import platform
from collections import Counter
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
import scipy
import sklearn
from scipy.ndimage import uniform_filter
from scipy.optimize import linear_sum_assignment
from skimage.color import rgb2gray
from skimage.feature import hog
from sklearn.cluster import AgglomerativeClustering, KMeans, SpectralClustering
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import (
    adjusted_rand_score,
    average_precision_score,
    calinski_harabasz_score,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    normalized_mutual_info_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    silhouette_samples,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

SEED = 2026
GROUPS = ("hazelnut", "zipper")
ROOT = Path(__file__).resolve().parent
WORK = ROOT / "work" if (ROOT / "work").exists() else ROOT
RESULTS = ROOT / "results_v2"


def read_labels(archive_path: Path, member: str) -> dict:
    with ZipFile(archive_path) as zf:
        return json.loads(zf.read(member))


def write_csv(path: Path, header, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def l2_normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(norms, eps)


def hand_features(images: np.ndarray) -> np.ndarray:
    feats = []
    for image in images:
        hist = np.concatenate(
            [
                np.bincount(channel.ravel() // 16, minlength=16)
                for channel in image.transpose(2, 0, 1)
            ]
        ) / (64 * 64)
        gradient = hog(
            rgb2gray(image),
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
        )
        feats.append(np.concatenate([normalize([hist])[0], normalize([gradient])[0]]))
    return normalize(np.asarray(feats, dtype=np.float32))


def hungarian_align(y_true: np.ndarray, y_pred: np.ndarray):
    n_c = len(np.unique(y_true))
    mat = confusion_matrix(y_true, y_pred, labels=np.arange(n_c))
    rows, cols = linear_sum_assignment(-mat)
    mapping = dict(zip(cols, rows))
    mapped = np.array([mapping[int(v)] for v in y_pred], dtype=int)
    acc = float(np.mean(y_true == mapped))
    return mapped, acc, mat[:, cols]


def cluster_metrics(y_true: np.ndarray, y_pred: np.ndarray, emb: np.ndarray) -> dict:
    _, acc, cm = hungarian_align(y_true, y_pred)
    return {
        "ari": float(adjusted_rand_score(y_true, y_pred)),
        "nmi": float(normalized_mutual_info_score(y_true, y_pred)),
        "acc": float(acc),
        "silhouette": float(silhouette_score(emb, y_pred)),
        "calinski_harabasz": float(calinski_harabasz_score(emb, y_pred)),
        "davies_bouldin": float(davies_bouldin_score(emb, y_pred)),
        "confusion_matrix": cm.tolist(),
    }


def run_task1():
    c = np.load(WORK / "cluster.npz", allow_pickle=False)
    names = [PurePosixPath(str(x)).name for x in c["names"]]
    rgb = c["rgb"]
    cls = c["cls"].astype(np.float32)

    labels = read_labels(WORK / "Cluster.zip", "Cluster/cluster_labels.json")
    categories, y_true = np.unique([labels[n] for n in names], return_inverse=True)
    classes = [str(x) for x in categories]

    hand = hand_features(rgb)
    dino_l2 = normalize(cls)
    pca_full = PCA(n_components=min(cls.shape), svd_solver="full").fit(dino_l2)
    cum_var = np.cumsum(pca_full.explained_variance_ratio_)

    dino_64 = normalize(PCA(n_components=64, svd_solver="full").fit_transform(dino_l2))
    dino_16 = normalize(PCA(n_components=16, svd_solver="full").fit_transform(dino_l2))
    dino_64_white = normalize(
        PCA(n_components=64, whiten=True, svd_solver="full").fit_transform(dino_l2)
    )

    methods = {}
    partitions = {}
    configs = [
        ("HOG+RGB / K-means", hand, KMeans(n_clusters=6, n_init=50, random_state=SEED).fit_predict(hand)),
        ("DINOv2 (384-D) / K-means", dino_l2, KMeans(n_clusters=6, n_init=50, random_state=SEED).fit_predict(dino_l2)),
        ("DINOv2 (PCA-64) / K-means", dino_64, KMeans(n_clusters=6, n_init=50, random_state=SEED).fit_predict(dino_64)),
        ("DINOv2 (PCA-16) / K-means", dino_16, KMeans(n_clusters=6, n_init=50, random_state=SEED).fit_predict(dino_16)),
        ("DINOv2 (PCA-64) / Ward", dino_64, AgglomerativeClustering(n_clusters=6, linkage="ward").fit_predict(dino_64)),
        (
            "DINOv2 (PCA-64) / Spectral",
            dino_64,
            SpectralClustering(n_clusters=6, affinity="nearest_neighbors", n_neighbors=20, random_state=SEED).fit_predict(dino_64),
        ),
        (
            "DINOv2 (PCA-64) / GMM",
            dino_64,
            GaussianMixture(n_components=6, covariance_type="diag", n_init=10, random_state=SEED).fit_predict(dino_64),
        ),
        (
            "DINOv2 (PCA-64 White) / K-means",
            dino_64_white,
            KMeans(n_clusters=6, n_init=50, random_state=SEED).fit_predict(dino_64_white),
        ),
    ]
    for name, space, pred in configs:
        methods[name] = cluster_metrics(y_true, pred, space)
        partitions[name] = pred

    dims = [2, 4, 8, 16, 32, 64, 128, 256, 384]
    pca_ablation = []
    for d in dims:
        if d == 384:
            emb = dino_l2
            evr = 1.0
        else:
            p = PCA(n_components=d, svd_solver="full")
            emb = normalize(p.fit_transform(dino_l2))
            evr = float(np.sum(p.explained_variance_ratio_))
        pred = KMeans(n_clusters=6, n_init=50, random_state=SEED).fit_predict(emb)
        m = cluster_metrics(y_true, pred, emb)
        pca_ablation.append(
            {
                "dim": d,
                "explained_variance": evr,
                "ari": m["ari"],
                "nmi": m["nmi"],
                "acc": m["acc"],
                "silhouette": m["silhouette"],
                "davies_bouldin": m["davies_bouldin"],
                "calinski_harabasz": m["calinski_harabasz"],
            }
        )

    k_sweep = {"dino": [], "hog": []}
    for k in range(2, 11):
        for tag, emb in (("dino", dino_64), ("hog", hand)):
            km = KMeans(n_clusters=k, n_init=50, random_state=SEED)
            pred = km.fit_predict(emb)
            k_sweep[tag].append(
                {
                    "k": k,
                    "inertia": float(km.inertia_),
                    "silhouette": float(silhouette_score(emb, pred)),
                    "calinski_harabasz": float(calinski_harabasz_score(emb, pred)),
                    "davies_bouldin": float(davies_bouldin_score(emb, pred)),
                }
            )

    stability = {}
    for tag, emb in (("HOG+RGB", hand), ("DINOv2-PCA64", dino_64), ("DINOv2-PCA16", dino_16)):
        aris, sils = [], []
        for s in range(30):
            pred = KMeans(n_clusters=6, n_init=1, init="k-means++", random_state=SEED + s).fit_predict(emb)
            aris.append(float(adjusted_rand_score(y_true, pred)))
            sils.append(float(silhouette_score(emb, pred)))
        stability[tag] = {
            "ari_mean": float(np.mean(aris)),
            "ari_std": float(np.std(aris)),
            "ari_min": float(np.min(aris)),
            "perfect_runs": int(sum(a >= 0.9999 for a in aris)),
            "total_runs": 30,
            "sil_mean": float(np.mean(sils)),
            "sil_std": float(np.std(sils)),
        }

    class_centroids = np.stack([l2_normalize(dino_64[y_true == i].mean(axis=0)) for i in range(6)])
    inter_cos = (class_centroids @ class_centroids.T).tolist()
    intra_cos = [float(np.mean(dino_64[y_true == i] @ class_centroids[i])) for i in range(6)]

    km_dino = partitions["DINOv2 (PCA-64) / K-means"]
    km_hog = partitions["HOG+RGB / K-means"]
    sil_dino = silhouette_samples(dino_64, km_dino)
    sil_hog = silhouette_samples(hand, km_hog)

    tsne_dino = TSNE(n_components=2, perplexity=30, init="pca", learning_rate="auto", random_state=SEED).fit_transform(dino_64)
    tsne_hog = TSNE(n_components=2, perplexity=30, init="pca", learning_rate="auto", random_state=SEED).fit_transform(hand)

    aligned_dino, _, _ = hungarian_align(y_true, km_dino)

    write_csv(
        RESULTS / "task1_predictions.csv",
        (
            "image",
            "true_category",
            "hog_kmeans",
            "dino_pca64_kmeans",
            "dino_pca16_kmeans",
            "dino_pca64_ward",
            "dino_pca64_spectral",
            "dino_pca64_gmm",
            "dino_kmeans_matched_category",
        ),
        zip(
            names,
            categories[y_true],
            partitions["HOG+RGB / K-means"],
            partitions["DINOv2 (PCA-64) / K-means"],
            partitions["DINOv2 (PCA-16) / K-means"],
            partitions["DINOv2 (PCA-64) / Ward"],
            partitions["DINOv2 (PCA-64) / Spectral"],
            partitions["DINOv2 (PCA-64) / GMM"],
            categories[aligned_dino],
        ),
    )

    return (
        {
            "counts": dict(Counter(str(x) for x in categories[y_true])),
            "category_order": classes,
            "methods": methods,
            "pca_ablation": pca_ablation,
            "k_sweep": k_sweep,
            "stability": stability,
            "inter_class_cosine": inter_cos,
            "intra_class_cosine": intra_cos,
        },
        {
            "t1_y_true": y_true,
            "t1_aligned_dino": aligned_dino,
            "t1_tsne_dino": tsne_dino,
            "t1_tsne_hog": tsne_hog,
            "t1_sil_dino": sil_dino,
            "t1_sil_hog": sil_hog,
            "t1_cum_var": cum_var,
        },
    )


def residual_smooth_patches(patches: np.ndarray, alpha: float = 0.35) -> np.ndarray:
    """Center-weighted residual 3x3 local neighborhood aggregation on (N, 256, D)."""
    raw = l2_normalize(patches.astype(np.float32), axis=-1)
    if alpha <= 0.0:
        return raw
    n, p, d = raw.shape
    h = int(round(math.sqrt(p)))
    grid = raw.reshape(n, h, h, d)
    avg = uniform_filter(grid, size=(1, 3, 3, 1), mode="nearest").reshape(n, p, d)
    return l2_normalize((1.0 - alpha) * raw + alpha * avg, axis=-1)


def greedy_coreset_indices(feats: np.ndarray, m: int, seed: int = SEED) -> np.ndarray:
    """k-center greedy coreset subsampling in projected cosine-distance space."""
    n = feats.shape[0]
    if m >= n:
        return np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(seed)
    proj_dim = min(64, feats.shape[1])
    proj = rng.standard_normal((feats.shape[1], proj_dim)).astype(np.float32) / math.sqrt(proj_dim)
    z = l2_normalize(feats @ proj, axis=-1)

    selected = np.empty(m, dtype=np.int64)
    first = int(rng.integers(0, n))
    selected[0] = first
    min_dist = 1.0 - (z @ z[first])
    min_dist[first] = -1.0

    for i in range(1, m):
        idx = int(np.argmax(min_dist))
        selected[i] = idx
        d = 1.0 - (z @ z[idx])
        np.minimum(min_dist, d, out=min_dist)
        min_dist[idx] = -1.0
    return selected


def score_patches_against_bank(
    query_patches: np.ndarray,
    bank: np.ndarray,
    reweight_k: int = 1,
    topk_spatial: int = 13,
    chunk_size: int = 32,
):
    """Score (N, 256, D) patches against (M, D) bank."""
    n, p, d = query_patches.shape
    bank_t = bank.T
    patch_scores = np.empty((n, p), dtype=np.float32)

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        q = query_patches[start:end].reshape(-1, d)
        sims = q @ bank_t
        if reweight_k <= 1:
            dist = 1.0 - sims.max(axis=1)
        else:
            part = np.partition(sims, -reweight_k, axis=1)[:, -reweight_k:]
            part = np.sort(part, axis=1)[:, ::-1]
            dists = 1.0 - part
            s_star = dists[:, 0]
            scale = 10.0
            exps = np.exp(np.clip(scale * dists, -30.0, 30.0))
            w = 1.0 - exps[:, 0] / np.maximum(exps.sum(axis=1), 1e-12)
            dist = w * s_star
        patch_scores[start:end] = dist.reshape(end - start, p)

    sorted_ps = np.sort(patch_scores, axis=1)[:, ::-1]
    img_scores = sorted_ps[:, :topk_spatial].mean(axis=1)
    h = int(round(math.sqrt(p)))
    return patch_scores.reshape(n, h, h), img_scores


def calibrate_threshold_oof(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Select threshold maximizing OOF F1, breaking ties by widest margin midpoint."""
    uniq = np.unique(scores)
    if len(uniq) <= 1:
        return float(uniq[0])
    mids = 0.5 * (uniq[:-1] + uniq[1:])
    best_f1 = -1.0
    best_thrs = []
    for thr in mids:
        pred = (scores >= thr).astype(int)
        f1 = f1_score(y_true, pred, zero_division=0)
        if f1 > best_f1 + 1e-12:
            best_f1 = f1
            best_thrs = [float(thr)]
        elif abs(f1 - best_f1) <= 1e-12:
            best_thrs.append(float(thr))
    return float(np.median(best_thrs))


def eval_binary(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    fpr, tpr, _ = roc_curve(y_true, scores)
    prec_c, rec_c, _ = precision_recall_curve(y_true, scores)
    return {
        "auc": float(roc_auc_score(y_true, scores)),
        "ap": float(average_precision_score(y_true, scores)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "threshold": float(threshold),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "fpr": fpr.tolist(),
        "tpr": tpr.tolist(),
        "pr_precision": prec_c.tolist(),
        "pr_recall": rec_c.tolist(),
    }


def run_task2():
    a = np.load(WORK / "anomaly.npz", allow_pickle=False)
    paths = [PurePosixPath(str(n)).parts[1:] for n in a["names"]]
    hashes = a["hashes"]
    hand = hand_features(a["rgb"])
    deep = normalize(a["cls"].astype(np.float32))
    patches_raw = a["patches"]

    labels = read_labels(
        WORK / "Image_Anomaly_Detection.zip",
        "Image_Anomaly_Detection/image_anomaly_labels.json",
    )

    results = {}
    plot_arrays = {}
    csv_rows = []

    for group in GROUPS:
        good = np.array([i for i, p in enumerate(paths) if p[:3] == (group, "train", "good")])
        bad = np.array([i for i, p in enumerate(paths) if p[:3] == (group, "train", "bad")])
        test = np.array([i for i, p in enumerate(paths) if p[:2] == (group, "test")])
        train = np.r_[good, bad]

        overlap = set(hashes[train]) & set(hashes[test])
        if overlap:
            raise ValueError(f"{group}: found {len(overlap)} exact train/test duplicates")

        y_tr = np.r_[np.zeros(len(good), dtype=int), np.ones(len(bad), dtype=int)]
        te_paths = ["/".join(paths[i]) for i in test]
        y_te = np.array([int(labels[p]["label"] == "bad") for p in te_paths], dtype=int)

        p_raw_tr = residual_smooth_patches(patches_raw[train], alpha=0.0)
        p_raw_te = residual_smooth_patches(patches_raw[test], alpha=0.0)
        p_res_tr = residual_smooth_patches(patches_raw[train], alpha=0.35)
        p_res_te = residual_smooth_patches(patches_raw[test], alpha=0.35)

        p_raw_good = p_raw_tr[: len(good)]
        p_res_good = p_res_tr[: len(good)]

        preds = {}

        # 1. Baseline Supervised: HOG+RGB / SVM
        m_hog = LinearSVC(C=1.0, class_weight="balanced", dual=False, random_state=SEED)
        m_hog.fit(hand[train], y_tr)
        preds["HOG+RGB / SVM"] = (m_hog.decision_function(hand[test]), 0.0, {})

        # 2. Baseline Supervised: DINOv2 / SVM (Fixed thr=0.0)
        m_dino_base = LinearSVC(C=1.0, class_weight="balanced", dual=False, random_state=SEED)
        m_dino_base.fit(deep[train], y_tr)
        preds["DINOv2 / SVM (Fixed)"] = (m_dino_base.decision_function(deep[test]), 0.0, {})

        # 3. Optimized Supervised A: DINOv2 / SVM (5-fold CV C + OOF Threshold Calibration)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        best_c, best_oof_auc, best_oof_f1, best_oof_svm = 1.0, -1.0, -1.0, None
        for c_val in (0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0):
            oof = np.zeros(len(train), dtype=np.float32)
            for tr_f, va_f in skf.split(deep[train], y_tr):
                clf = LinearSVC(C=c_val, class_weight="balanced", dual=False, random_state=SEED)
                clf.fit(deep[train][tr_f], y_tr[tr_f])
                oof[va_f] = clf.decision_function(deep[train][va_f])
            oof_auc = roc_auc_score(y_tr, oof)
            thr_c = calibrate_threshold_oof(y_tr, oof)
            oof_f1 = f1_score(y_tr, (oof >= thr_c).astype(int))
            if (oof_f1 > best_oof_f1 + 1e-6) or (abs(oof_f1 - best_oof_f1) <= 1e-6 and oof_auc > best_oof_auc):
                best_c, best_oof_auc, best_oof_f1, best_oof_svm = c_val, oof_auc, oof_f1, oof

        thr_svm_cal = calibrate_threshold_oof(y_tr, best_oof_svm)
        m_dino_cal = LinearSVC(C=best_c, class_weight="balanced", dual=False, random_state=SEED)
        m_dino_cal.fit(deep[train], y_tr)
        sc_svm_cal = m_dino_cal.decision_function(deep[test])
        preds["DINOv2 / SVM (OOF-Calib)"] = (
            sc_svm_cal,
            thr_svm_cal,
            {"best_C": best_c, "oof_auc": float(best_oof_auc), "oof_f1": float(best_oof_f1)},
        )

        # 4. Unsupervised (Normal-Only) Ablation Chain
        # 4a. Baseline Patch NN (exact reproduction)
        bank_idx, val_idx = train_test_split(np.arange(len(good)), test_size=0.2, random_state=SEED)
        ref_flat_base = p_raw_good[bank_idx].reshape(-1, 384)
        rand_sel = np.random.default_rng(SEED).choice(len(ref_flat_base), size=4096, replace=False)
        bank_base = ref_flat_base[rand_sel]
        _, sc_val_base = score_patches_against_bank(p_raw_good[val_idx], bank_base, reweight_k=1, topk_spatial=13)
        _, sc_te_base = score_patches_against_bank(p_raw_te, bank_base, reweight_k=1, topk_spatial=13)
        thr_base = float(np.quantile(sc_val_base, 0.95))
        preds["Patch NN (Baseline)"] = (sc_te_base, thr_base, {})

        # 4b. + Residual 3x3 Neighborhood Aggregation
        ref_flat_res = p_res_good[bank_idx].reshape(-1, 384)
        bank_res_rand = ref_flat_res[rand_sel]
        _, sc_val_res = score_patches_against_bank(p_res_good[val_idx], bank_res_rand, reweight_k=1, topk_spatial=13)
        _, sc_te_res = score_patches_against_bank(p_res_te, bank_res_rand, reweight_k=1, topk_spatial=13)
        thr_res = float(np.quantile(sc_val_res, 0.95))
        preds["PatchCore (+ResPool)"] = (sc_te_res, thr_res, {})

        # 4c. + Greedy Coreset (2048 prototypes)
        coreset_idx_80 = greedy_coreset_indices(ref_flat_res, 2048, seed=SEED)
        bank_core_80 = ref_flat_res[coreset_idx_80]
        _, sc_val_core = score_patches_against_bank(p_res_good[val_idx], bank_core_80, reweight_k=1, topk_spatial=13)
        _, sc_te_core = score_patches_against_bank(p_res_te, bank_core_80, reweight_k=1, topk_spatial=13)
        thr_core = float(np.quantile(sc_val_core, 0.95))
        preds["PatchCore (+Coreset)"] = (sc_te_core, thr_core, {})

        # 4d. Full Optimized PatchCore-Opt: ResPool + Full-Normal Coreset + Density Reweight (k=9) + 5-Fold LOIO Calibration
        oof_norm_scores = np.empty(len(good), dtype=np.float32)
        fold_ids = np.arange(len(good)) % 5
        for f in range(5):
            vm = fold_ids == f
            tr_p = p_res_good[~vm].reshape(-1, 384)
            c_idx = greedy_coreset_indices(tr_p, 2048, seed=SEED + f)
            _, f_sc = score_patches_against_bank(p_res_good[vm], tr_p[c_idx], reweight_k=9, topk_spatial=13)
            oof_norm_scores[vm] = f_sc

        full_norm_flat = p_res_good.reshape(-1, 384)
        full_core_idx = greedy_coreset_indices(full_norm_flat, 2048, seed=SEED)
        full_bank = full_norm_flat[full_core_idx]
        patch_maps_te, sc_te_opt = score_patches_against_bank(
            p_res_te, full_bank, reweight_k=9, topk_spatial=13
        )
        thr_opt = float(np.quantile(oof_norm_scores, 0.95))
        preds["PatchCore-Opt (Normal-Only)"] = (
            sc_te_opt,
            thr_opt,
            {"loio_norm_q95": thr_opt},
        )

        # 5. Optimized Supervised B: Score-Level Global-Local Late Fusion (Leak-Free OOF)
        oof_local_sc = np.empty(len(train), dtype=np.float32)
        for fold_i, (tr_f, va_f) in enumerate(skf.split(deep[train], y_tr)):
            tr_good_f = tr_f[y_tr[tr_f] == 0]
            tr_p = p_res_tr[tr_good_f].reshape(-1, 384)
            c_idx = greedy_coreset_indices(tr_p, 2048, seed=SEED + 100 + fold_i)
            _, va_sc = score_patches_against_bank(p_res_tr[va_f], tr_p[c_idx], reweight_k=9, topk_spatial=13)
            oof_local_sc[va_f] = va_sc

        # Standardize global OOF scores and local OOF scores using training stats only
        g_mu, g_sd = float(best_oof_svm.mean()), float(best_oof_svm.std() + 1e-8)
        l_mu, l_sd = float(oof_local_sc.mean()), float(oof_local_sc.std() + 1e-8)
        z_g_oof = (best_oof_svm - g_mu) / g_sd
        z_l_oof = (oof_local_sc - l_mu) / l_sd

        best_beta, best_lf_f1, best_lf_auc, best_lf_oof = 0.2, -1.0, -1.0, None
        for beta in (0.1, 0.2, 0.3, 0.4, 0.5):
            comb = (1.0 - beta) * z_g_oof + beta * z_l_oof
            lf_auc = roc_auc_score(y_tr, comb)
            thr_b = calibrate_threshold_oof(y_tr, comb)
            lf_f1 = f1_score(y_tr, (comb >= thr_b).astype(int))
            if (lf_f1 > best_lf_f1 + 1e-6) or (abs(lf_f1 - best_lf_f1) <= 1e-6 and lf_auc > best_lf_auc):
                best_beta, best_lf_f1, best_lf_auc, best_lf_oof = beta, lf_f1, lf_auc, comb

        thr_fusion = calibrate_threshold_oof(y_tr, best_lf_oof)
        z_g_te = (sc_svm_cal - g_mu) / g_sd
        z_l_te = (sc_te_opt - l_mu) / l_sd
        sc_fusion = (1.0 - best_beta) * z_g_te + best_beta * z_l_te
        preds["DINOv2 / Global-Local Fusion"] = (
            sc_fusion,
            thr_fusion,
            {"best_beta": best_beta, "oof_auc": float(best_lf_auc), "oof_f1": float(best_lf_f1)},
        )

        group_metrics = {}
        for mname, (sc, thr, extra) in preds.items():
            em = eval_binary(y_te, sc, thr)
            em.update(extra)
            group_metrics[mname] = em

        results[group] = {
            "train_good": int(len(good)),
            "train_bad": int(len(bad)),
            "test_good": int((y_te == 0).sum()),
            "test_bad": int((y_te == 1).sum()),
            "metrics": group_metrics,
        }

        plot_arrays[f"t2_{group}_y_te"] = y_te
        plot_arrays[f"t2_{group}_paths"] = np.array(te_paths)
        plot_arrays[f"t2_{group}_patch_maps"] = patch_maps_te
        for short, mname in (
            ("hog", "HOG+RGB / SVM"),
            ("svm_fixed", "DINOv2 / SVM (Fixed)"),
            ("svm_cal", "DINOv2 / SVM (OOF-Calib)"),
            ("fusion", "DINOv2 / Global-Local Fusion"),
            ("patch_base", "Patch NN (Baseline)"),
            ("patch_opt", "PatchCore-Opt (Normal-Only)"),
        ):
            plot_arrays[f"t2_{group}_sc_{short}"] = preds[mname][0]
            plot_arrays[f"t2_{group}_thr_{short}"] = np.array([preds[mname][1]], dtype=np.float32)

        for i, pth in enumerate(te_paths):
            csv_rows.append(
                [
                    pth,
                    int(y_te[i]),
                    float(preds["HOG+RGB / SVM"][0][i]),
                    int(preds["HOG+RGB / SVM"][0][i] >= preds["HOG+RGB / SVM"][1]),
                    float(preds["DINOv2 / SVM (Fixed)"][0][i]),
                    int(preds["DINOv2 / SVM (Fixed)"][0][i] >= preds["DINOv2 / SVM (Fixed)"][1]),
                    float(preds["DINOv2 / SVM (OOF-Calib)"][0][i]),
                    int(preds["DINOv2 / SVM (OOF-Calib)"][0][i] >= preds["DINOv2 / SVM (OOF-Calib)"][1]),
                    float(preds["DINOv2 / Global-Local Fusion"][0][i]),
                    int(preds["DINOv2 / Global-Local Fusion"][0][i] >= preds["DINOv2 / Global-Local Fusion"][1]),
                    float(preds["Patch NN (Baseline)"][0][i]),
                    int(preds["Patch NN (Baseline)"][0][i] >= preds["Patch NN (Baseline)"][1]),
                    float(preds["PatchCore-Opt (Normal-Only)"][0][i]),
                    int(preds["PatchCore-Opt (Normal-Only)"][0][i] >= preds["PatchCore-Opt (Normal-Only)"][1]),
                ]
            )

    write_csv(
        RESULTS / "task2_predictions.csv",
        (
            "image",
            "true_label",
            "hog_svm_score",
            "hog_svm_pred",
            "dino_svm_fixed_score",
            "dino_svm_fixed_pred",
            "dino_svm_cal_score",
            "dino_svm_cal_pred",
            "dino_fusion_score",
            "dino_fusion_pred",
            "patch_nn_base_score",
            "patch_nn_base_pred",
            "patchcore_opt_score",
            "patchcore_opt_pred",
        ),
        csv_rows,
    )

    model_names = list(results[GROUPS[0]]["metrics"].keys())
    results["macro"] = {}
    for mname in model_names:
        results["macro"][mname] = {
            k: float(np.mean([results[g]["metrics"][mname][k] for g in GROUPS]))
            for k in ("auc", "ap", "precision", "recall", "f1")
        }

    return results, plot_arrays


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=4):
        t1_metrics, t1_arrays = run_task1()
        t2_metrics, t2_arrays = run_task2()

    full_metrics = {
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__,
        },
        "seed": SEED,
        "cluster": t1_metrics,
        "anomaly": t2_metrics,
    }
    (RESULTS / "metrics_v2.json").write_text(
        json.dumps(full_metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    np.savez_compressed(RESULTS / "plot_cache.npz", **t1_arrays, **t2_arrays)
    (RESULTS / "DONE.txt").write_text("OK\n", encoding="utf-8")


if __name__ == "__main__":
    main()
