"""ViF-Bench full-metric evaluation (paired-macro Skyra protocol + pooled overall) with paired bootstrap.

Usage
  python eval_metrics.py PRED.jsonl [--out DIR]                 # metrics for one model
  python eval_metrics.py A.jsonl --compare B.jsonl [--B 2000]   # A - B differences with 95% CI

Accepted prediction formats (one JSON object per line, or a JSON list):
  ours : {"video_id", "generator", "label" (0 real / 1 fake), "score"}   score = log-odds, Fake if score > thr
  skyra: {"video_id", "aigc_model_name", "gt", "answer", optional "score"}  (output of official eval_vifbench.py)
         answer not equal to "real" counts as Fake, exactly like the official compute_paired_metrics.

Protocol
  * Real/Fake pairing by base video id (spaces -> underscores, ".mp4" stripped), as in the official script.
  * Paired-macro: for every generator, metrics on {paired fakes} + {their real counterparts}; then the
    unweighted mean over generators (Skyra Table 1).  Overall: pooled over all 3,160 videos.
  * Threshold fixed at 0 (argmax).  Score-based metrics (AUROC, AP, EER, TPR@FPR) need a continuous score.
"""
import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent)); import _bootstrap  # noqa: E402,F401
import argparse, collections, csv, json, math, os, re
import numpy as np

T2V = {"Wan2.1-T2V-1.3B", "CogVideoX1.5-5B-T", "Wan2.2-TI2V-5B-T", "HunyuanVideo", "Wan2.1-VACE-1.3B-T",
       "Wan2.2-T2V-14B", "SkyReels-V2", "LTX-Video-13B-T"}
I2V_OPEN = {"Wan2.2-TI2V-5B-I", "HunyuanVideo-I2V", "Wan2.2-I2V-14B", "SkyReels-V2-I2V-14B-540P", "LTX-Video-13B-I"}
COMMERCIAL = {"gen4-turbo", "hailuo", "pika-v2", "pixverse-v4-5", "kling-v1", "sora-2"}
SEEN = {"Wan2.1-T2V-1.3B", "CogVideoX1.5-5B-T", "Wan2.2-TI2V-5B-T", "Wan2.2-TI2V-5B-I", "HunyuanVideo", "HunyuanVideo-I2V"}
ORDER = ["Wan2.1-T2V-1.3B", "CogVideoX1.5-5B-T", "Wan2.2-TI2V-5B-T", "Wan2.2-TI2V-5B-I", "HunyuanVideo",
         "HunyuanVideo-I2V", "Wan2.1-VACE-1.3B-T", "Wan2.2-T2V-14B", "Wan2.2-I2V-14B", "SkyReels-V2",
         "SkyReels-V2-I2V-14B-540P", "LTX-Video-13B-T", "LTX-Video-13B-I", "gen4-turbo", "hailuo", "pika-v2",
         "pixverse-v4-5", "kling-v1", "sora-2"]


def norm_id(v):
    return os.path.basename(str(v).rstrip("/")).replace(" ", "_").removesuffix(".mp4")


def real_source(b):
    if re.search(r"-\d+$", b): return "Panda-70M"
    if re.search(r"_\d{6}_\d{6}$", b): return "Kinetics-400"
    return "HD-VILA"


def load(path, thr=0.0):
    txt = open(path, encoding="utf-8").read().strip()
    rows = json.loads(txt) if txt.startswith("[") else [json.loads(l) for l in txt.splitlines() if l.strip()]
    real, fake, has_score, errors = {}, collections.defaultdict(dict), True, 0
    for r in rows:
        gen = r.get("generator", r.get("aigc_model_name"))
        if "label" in r: lab = int(r["label"])
        else: lab = 0 if str(r["gt"]).lower() == "real" else 1
        if gen is None or str(gen).lower() == "real": lab, gen = 0, "Real"
        if "score" in r and r["score"] is not None and not (isinstance(r["score"], float) and math.isnan(r["score"])):
            s = float(r["score"])
            pred = int(s > thr)
        else:
            has_score = False
            ans = str(r.get("answer", "")).strip().lower()
            errors += ans not in ("real", "fake")
            pred = 0 if ans == "real" else 1
            s = float(pred)
        b = norm_id(r["video_id"])
        if lab == 0: real[b] = (s, pred)
        else: fake[gen][b] = (s, pred)
    return dict(real=real, fake=fake, has_score=has_score, errors=errors, n=len(rows))


# ---------------------------------------------------------------- metric primitives (weights = bootstrap counts)
def cls_metrics(y, p, w=None):
    y, p = np.asarray(y), np.asarray(p)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    tp = float((w * ((y == 1) & (p == 1))).sum()); fn = float((w * ((y == 1) & (p == 0))).sum())
    fp = float((w * ((y == 0) & (p == 1))).sum()); tn = float((w * ((y == 0) & (p == 0))).sum())
    n = tp + fn + fp + tn
    d = lambda a, b: a / b if b else 0.0
    rec, spec = d(tp, tp + fn), d(tn, tn + fp)
    prec, npv = d(tp, tp + fp), d(tn, tn + fn)
    f1 = d(2 * prec * rec, prec + rec); f1_real = d(2 * npv * spec, npv + spec)
    acc = d(tp + tn, n); bacc = (rec + spec) / 2
    mcc_den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = d(tp * tn - fp * fn, mcc_den)
    pe = d((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp), n * n)
    kappa = d(acc - pe, 1 - pe)
    return dict(acc=acc, bacc=bacc, precision=prec, recall=rec, specificity=spec, fpr=1 - spec, fnr=1 - rec,
                npv=npv, f1=f1, f1_real=f1_real, macro_f1=(f1 + f1_real) / 2, mcc=mcc, kappa=kappa,
                tp=tp, fp=fp, tn=tn, fn=fn)


def rank_metrics(y, s, w=None):
    y, s = np.asarray(y), np.asarray(s, float)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    keep = w > 0; y, s, w = y[keep], s[keep], w[keep]
    pos, neg = y == 1, y == 0
    if pos.sum() == 0 or neg.sum() == 0: return {}
    # weighted AUROC via sorted scores (ties count 1/2)
    order = np.argsort(-s, kind="mergesort"); s_o, y_o, w_o = s[order], y[order], w[order]
    uniq, idx = np.unique(-s_o, return_index=True)
    tp_c = np.cumsum(w_o * (y_o == 1)); fp_c = np.cumsum(w_o * (y_o == 0))
    ends = np.r_[idx[1:] - 1, len(s_o) - 1]
    tps, fps = np.r_[0, tp_c[ends]], np.r_[0, fp_c[ends]]
    P, N = tps[-1], fps[-1]
    tpr, fpr = tps / P, fps / N
    auroc = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))
    prec = np.divide(tps[1:], tps[1:] + fps[1:])
    ap = float(np.sum((tpr[1:] - tpr[:-1]) * prec))
    fnr = 1 - tpr; k = int(np.argmin(np.abs(fnr - fpr))); eer = float((fnr[k] + fpr[k]) / 2)
    out = dict(auroc=auroc, ap=ap, eer=eer)
    for t in (0.01, 0.05, 0.10):
        ok = fpr <= t + 1e-12
        out[f"tpr@fpr{int(t*100)}"] = float(tpr[ok].max()) if ok.any() else 0.0
    return out


# ---------------------------------------------------------------- aggregation
def evaluate(D, w_real=None):
    """w_real: dict real_id -> bootstrap count (None = all ones)."""
    wr = (lambda b: 1.0) if w_real is None else (lambda b: float(w_real.get(b, 0)))
    per = {}
    for g in [g for g in ORDER if g in D["fake"]] + sorted(set(D["fake"]) - set(ORDER)):
        ys, ps, ss, ws = [], [], [], []
        for b, (sf, pf) in D["fake"][g].items():
            if b not in D["real"]: continue
            sr, pr = D["real"][b]; w = wr(b)
            ys += [0, 1]; ps += [pr, pf]; ss += [sr, sf]; ws += [w, w]
        if not ys or sum(ws) == 0: continue
        m = cls_metrics(ys, ps, ws); m["num_pairs"] = len(ys) // 2
        if D["has_score"]: m.update(rank_metrics(ys, ss, ws))
        per[g] = m
    keys = [k for k in next(iter(per.values())) if k not in ("tp", "fp", "tn", "fn", "num_pairs")]
    mean = lambda gs: {k: float(np.mean([per[g][k] for g in gs if g in per])) for k in keys} if any(g in per for g in gs) else {}
    groups = dict(T2V_open=T2V, I2V_open=I2V_OPEN, commercial=COMMERCIAL, seen_generators=SEEN,
                  unseen_generators=set(per) - SEEN)
    out = dict(paired_macro=mean(per), per_generator=per,
               group_macro={k: mean(v) for k, v in groups.items()})
    # pooled overall (all real + all fake videos, no pairing)
    ys, ps, ss, ws = [], [], [], []
    for b, (s, p) in D["real"].items():
        ys.append(0); ps.append(p); ss.append(s); ws.append(wr(b))
    for g in D["fake"]:
        for b, (s, p) in D["fake"][g].items():
            ys.append(1); ps.append(p); ss.append(s); ws.append(wr(b) if w_real is not None and b in D["real"] else 1.0)
    ov = cls_metrics(ys, ps, ws)
    if D["has_score"]: ov.update(rank_metrics(ys, ss, ws))
    out["overall"] = ov
    src = collections.defaultdict(list)
    for b, (s, p) in D["real"].items(): src[real_source(b)].append(p)
    out["real_fpr_by_source"] = {k: dict(n=len(v), fpr=float(np.mean(v))) for k, v in src.items()}
    out["meta"] = dict(n_rows=D["n"], n_real=len(D["real"]), n_fake=sum(len(v) for v in D["fake"].values()),
                       paired_fakes=sum(m["num_pairs"] for m in per.values()), has_score=D["has_score"],
                       unparsed_answers=D["errors"])
    return out


HEAD = ["acc", "bacc", "precision", "recall", "specificity", "fpr", "fnr", "f1", "f1_real", "macro_f1", "mcc",
        "kappa", "auroc", "ap", "eer", "tpr@fpr1", "tpr@fpr5", "tpr@fpr10"]


def write(res, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    json.dump(res, open(os.path.join(out_dir, f"{name}_metrics.json"), "w"), indent=2)
    with open(os.path.join(out_dir, f"{name}_metrics.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["row", "num_pairs"] + HEAD)
        for g, m in res["per_generator"].items(): w.writerow([g, m["num_pairs"]] + [m.get(k, "") for k in HEAD])
        for k, m in res["group_macro"].items(): w.writerow([f"macro:{k}", ""] + [m.get(x, "") for x in HEAD])
        w.writerow(["PAIRED_MACRO", ""] + [res["paired_macro"].get(k, "") for k in HEAD])
        w.writerow(["OVERALL_POOLED", ""] + [res["overall"].get(k, "") for k in HEAD])


def show(res, name):
    pm, ov = res["paired_macro"], res["overall"]
    fmt = lambda m: "  ".join(f"{k}={100*m[k]:.2f}" for k in HEAD if k in m)
    print(f"== {name}  {res['meta']}")
    print("  paired-macro :", fmt(pm))
    print("  overall      :", fmt(ov))
    print("  real FPR by source:", {k: round(100 * v['fpr'], 2) for k, v in res["real_fpr_by_source"].items()})


def bootstrap(A, B, n=2000, seed=0, keys=HEAD):
    ids = sorted(set(A["real"]) & set(B["real"]))
    rng = np.random.default_rng(seed); diffs = collections.defaultdict(list)
    for _ in range(n):
        cnt = collections.Counter(rng.choice(ids, len(ids), replace=True))
        ra, rb = evaluate(A, cnt)["paired_macro"], evaluate(B, cnt)["paired_macro"]
        for k in keys:
            if k in ra and k in rb: diffs[k].append(ra[k] - rb[k])
    base_a, base_b = evaluate(A)["paired_macro"], evaluate(B)["paired_macro"]
    return {k: dict(diff=base_a[k] - base_b[k], lo=float(np.percentile(v, 2.5)), hi=float(np.percentile(v, 97.5)))
            for k, v in diffs.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pred"); ap.add_argument("--compare"); ap.add_argument("--out", default="metrics_out")
    ap.add_argument("--thr", type=float, default=0.0); ap.add_argument("--B", type=int, default=2000)
    a = ap.parse_args()
    A = load(a.pred, a.thr); name = os.path.splitext(os.path.basename(a.pred))[0]
    ra = evaluate(A); show(ra, name); write(ra, a.out, name)
    if a.compare:
        Bd = load(a.compare, a.thr); rb = evaluate(Bd); show(rb, os.path.basename(a.compare))
        ci = bootstrap(A, Bd, a.B)
        print(f"== paired bootstrap (B={a.B}, resampling real ids): {name} - {os.path.basename(a.compare)}")
        for k, v in ci.items():
            sig = "*" if v["lo"] > 0 or v["hi"] < 0 else " "
            print(f"  {k:10s} {100*v['diff']:+7.2f}  [{100*v['lo']:+.2f}, {100*v['hi']:+.2f}] {sig}")
        json.dump(ci, open(os.path.join(a.out, f"{name}_vs_{os.path.splitext(os.path.basename(a.compare))[0]}_bootstrap.json"), "w"), indent=2)
