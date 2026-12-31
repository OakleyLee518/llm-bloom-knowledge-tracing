# -*- coding: utf-8 -*-
"""KAPS 補訓練：從已下載的 predictions.npz 補算 XES3G5M 已標註子集的指標。

只讀：不訓練、不改結果檔。輸出寫到 Fable_final_audit/reports/kaps_labeled_subset.csv。
「已標註題目」的定義與原程式 eval_kt3_baseline_labeled.py 相同：
direct_majority.csv 與 reflective_majority.csv 的 item_id 聯集；
選取方式與 training/trainer.py 相同（np.isin(題號, 已標註題目)），accuracy 用 p > 0.5。

用法（在 manuscript_R3/ 下）：
    PYTHONIOENCODING=utf-8 python Fable_final_audit/scripts/kaps_labeled.py
"""
import csv
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
RES = os.path.join(ROOT, "05_實驗程式碼", "results_kaps_stage2_trained")
OUT = os.path.normpath(os.path.join(HERE, "..", "reports", "kaps_labeled_subset.csv"))
LEVELS = [0, 25, 50, 75, 100]
SEEDS = [42, 123, 456]
PHASES = ["baseline", "direct", "reflective"]
VERS = ["S1", "T0", "T1", "T2"]


def label_dir():
    for p in (os.path.join(ROOT, "04_資料集與Q-Matrix", "bloom_labels_xes"),
              os.path.join(ROOT, "05_實驗程式碼", "kaps_stage2_trained_vm", "data", "bloom_labels_xes")):
        if os.path.exists(os.path.join(p, "direct_majority.csv")):
            return p
    raise SystemExit("找不到 bloom_labels_xes")


def labeled_items():
    d = label_dir()
    s = set()
    for ph in ("direct", "reflective"):
        with open(os.path.join(d, ph + "_majority.csv"), encoding="utf-8-sig") as f:
            s |= {int(float(r["item_id"])) for r in csv.DictReader(f)}
    return d, np.array(sorted(s), dtype=np.int64)


def met(y, p):
    return (float(roc_auc_score(y, p)),
            float(((p > 0.5).astype(int) == y).mean()),
            float(np.sqrt(((p - y) ** 2).mean())))


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


def main():
    d, lab = labeled_items()
    print("標籤資料夾：", d)
    print("已標註題目數：", len(lab))
    scores = {}
    with open(os.path.join(RES, "all_scores.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            scores[(r["dataset"], r["phase"], int(r["completeness"]), int(r["seed"]))] = r

    rows, maxdiff, covs = [], 0.0, []
    for ph in PHASES:
        for lv in LEVELS:
            for sd in SEEDS:
                z = np.load(os.path.join(RES, "xes3g5m_%s_%dpct" % (ph, lv), "seed_%d" % sd, "predictions.npz"))
                y = z["y_warm"].astype(np.int64)
                it = z["item_warm"].astype(np.int64)
                sel = np.isin(it, lab)
                covs.append(float(sel.mean()))
                row = dict(dataset="xes3g5m", phase=ph, completeness=lv, seed=sd,
                           labeled_coverage=round(float(sel.mean()), 4), n_labeled=int(sel.sum()))
                ref = scores[("xes3g5m", ph, lv, sd)]
                for v in VERS:
                    p = z[v + "_warm"].astype(np.float64)
                    full = met(y, p)[0]
                    maxdiff = max(maxdiff, abs(full - float(ref[v + "_warm_auc"])))
                    a, acc, rm = met(y[sel], p[sel])
                    row[v + "_auc_labeled"] = a
                    row[v + "_accuracy_labeled"] = acc
                    row[v + "_rmse_labeled"] = rm
                    row[v + "_auc_full"] = full
                rows.append(row)
    print("涵蓋率（已標註題目的作答占測試作答）：%.4f 到 %.4f" % (min(covs), max(covs)))
    print("全測試集 AUC 與 all_scores.csv 的最大差：%.2e（核對用）" % maxdiff)

    with open(OUT, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
    print("已寫入：", OUT)

    get = {(r["phase"], r["completeness"], r["seed"]): r for r in rows}
    print()
    print("=== 已標註子集 AUC：三個 seed、五種完整度的平均 ===")
    for ph in PHASES:
        print("%-10s " % ph + "  ".join(
            "%s=%.4f" % (v, mean(r[v + "_auc_labeled"] for r in rows if r["phase"] == ph)) for v in VERS))
    print()
    print("=== 已標註子集：各完整度的平均（baseline／direct／reflective）===")
    for v in ("T0", "T1"):
        for ph in PHASES:
            print("%s %-10s " % (v, ph) + " ".join(
                "%.4f" % mean(r[v + "_auc_labeled"] for r in rows if r["phase"] == ph and r["completeness"] == lv)
                for lv in LEVELS))
    print()
    print("=== Bloom 效果（Bloom − baseline，同完整度、同 seed 配對，15 組）===")
    for scope in ("labeled", "full"):
        for ph in ("direct", "reflective"):
            for v in ("T0", "T1", "T2"):
                dlist = [get[(ph, lv, sd)]["%s_auc_%s" % (v, scope)] - get[("baseline", lv, sd)]["%s_auc_%s" % (v, scope)]
                         for lv in LEVELS for sd in SEEDS]
                print("%-7s %-10s %s  mean=%+.4f  min=%+.4f  max=%+.4f  >0: %d/15" % (
                    scope, ph, v, mean(dlist), min(dlist), max(dlist), sum(1 for x in dlist if x > 0)))
    print()
    print("=== 補訓練的改變（T1 − T0），已標註子集，15 組 ===")
    for ph in PHASES:
        dlist = [r["T1_auc_labeled"] - r["T0_auc_labeled"] for r in rows if r["phase"] == ph]
        print("%-10s mean=%+.4f  min=%+.4f  max=%+.4f  >0: %d/15" % (
            ph, mean(dlist), min(dlist), max(dlist), sum(1 for x in dlist if x > 0)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
