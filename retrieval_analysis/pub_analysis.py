"""Two-way decomposition of the public SRSA transfer table and of the predictor F.

Reproduces the numbers of docs/06 from
  (1) the public table   SRSA/data/eval_transfer/eval{s}_task{t}.txt  (NVlabs/SRSA, not redistributed here)
  (2) recorded F predictions in predictions/pub5_all_f{fold}_s{seed}.json
      (F retrained with the public SRSA code and settings on 80 tasks, predicted on the held-out 20; 5 folds x 3 seeds)

Usage:  python pub_analysis.py /path/to/SRSA/data/eval_transfer
CPU only, deterministic, a few seconds.
"""
import glob, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def load_table(d):
    tasks = sorted({os.path.basename(p)[4:9] for p in glob.glob(f"{d}/eval*_task*.txt")})
    y = {}
    for s in tasks:
        for t in tasks:
            if s == t:
                continue
            p = f"{d}/eval{s}_task{t}.txt"
            y[(s, t)] = float(open(p).read().split()[0]) if os.path.exists(p) else 0.0  # missing file = 0.0, as in SRSA PairData
    return tasks, y


def decompose(Y, M, tol=1e-12, max_iter=10000):
    """y = mu + a_s + b_t + g_st on observed cells M, alternating least squares; sum a = sum b = 0."""
    Y = np.where(M, Y, 0.0); ns, nt = M.sum(1), M.sum(0)
    mu, a, b = Y[M].mean(), np.zeros(Y.shape[0]), np.zeros(Y.shape[1])
    for _ in range(max_iter):
        a2 = np.where(M, Y - mu - b[None], 0).sum(1) / np.maximum(ns, 1)
        b2 = np.where(M, Y - mu - a2[:, None], 0).sum(0) / np.maximum(nt, 1)
        mu2 = np.where(M, Y - a2[:, None] - b2[None], 0).sum() / M.sum()
        d = max(abs(a2 - a).max(), abs(b2 - b).max(), abs(mu2 - mu)); a, b, mu = a2, b2, mu2
        if d < tol:
            break
    ma, mb = a[ns > 0].mean(), b[nt > 0].mean(); a, b, mu = a - ma, b - mb, mu + ma + mb
    return mu, a, b, np.where(M, Y - mu - a[:, None] - b[None], 0.0)


def within_target_share(a, g, M):
    """Share of generality in the within-target differences between candidates: sum a_c^2 / (sum a_c^2 + sum g_c^2)."""
    sa = sg = 0.0
    for j in range(M.shape[1]):
        m = M[:, j]
        if m.sum() < 2:
            continue
        ac, gc = a[m] - a[m].mean(), g[m, j] - g[m, j].mean()
        sa += (ac ** 2).sum(); sg += (gc ** 2).sum()
    return sa / (sa + sg), sa, sg


def main(d):
    tasks, y = load_table(d)
    ix = {t: i for i, t in enumerate(tasks)}
    Y = np.zeros((len(tasks),) * 2); M = ~np.eye(len(tasks), dtype=bool)
    for (s, t), v in y.items():
        Y[ix[s], ix[t]] = v
    mu, a, b, g = decompose(Y, M)
    share, _, _ = within_target_share(a, g, M)
    print(f"[truth, 100x100] mean {mu:.3f}; within-target generality share {share:.3f} (compatibility {1 - share:.3f})")
    top = np.argsort(-a)[:5]
    print("  top-5 generality:", ", ".join(f"{tasks[i]} {a[i]:+.3f}" for i in top))
    t = "01053"; j = ix[t]
    for s in ["01029", "00141"]:
        i = ix[s]
        print(f"  {s}->{t}: {mu:.3f} {a[i]:+.3f} {b[j]:+.3f} {g[i, j]:+.3f} = {Y[i, j]:.3f}")

    # ---------- F, 5-fold x 3 seeds ----------
    preds = {}
    for p in sorted(glob.glob(f"{HERE}/predictions/pub5_all_f*_s*.json")):
        m = json.load(open(p))["meta"]; f, k = int(m["id"].split("_f")[1][0]), m["seed"]
        preds[(f, k)] = {tuple(key.split("|")): v for key, v in json.load(open(p))["pred"].items()}
    TOP5_ALL = {tasks[i] for i in top}
    folds = sorted({f for f, _ in preds}); seeds = sorted({k for _, k in preds})
    loss = {"best": [], "generalist": [], "F": [], "random": []}; top5 = {"generalist": [], "F": []}
    best_match = 0; n_t = 0; R, P = [], []; picks = 0; picks_top5 = 0; n_pick = 0
    for k in seeds:
        num = den = 0.0; gh_all, gt_all = [], []
        for f in folds:
            pr = preds[(f, k)]
            cands = sorted({s for s, _ in pr}); targets = sorted({t for _, t in pr})
            rm = {s: np.mean([y[(s, u)] for u in cands if u != s]) for s in cands}       # training cells, no diagonal
            gen_order = sorted(cands, key=lambda s: -rm[s])
            topgen5 = set(gen_order[:5])
            for t in targets:
                truth = {s: y[(s, t)] for s in cands}; best = max(truth.values())
                f_order = sorted(cands, key=lambda s: -pr[(s, t)])
                F_pick = f_order[0]; n_pick += 1; picks += F_pick in topgen5; picks_top5 += F_pick in TOP5_ALL
                if k == seeds[0]:
                    n_t += 1
                    loss["best"].append(0.0)
                    loss["generalist"].append(best - truth[gen_order[0]])
                    loss["random"].append(best - np.mean(list(truth.values())))
                    top5["generalist"].append(best - max(truth[s] for s in gen_order[:5]))
                    best_match += truth[gen_order[0]] == best
                loss["F"].append(best - truth[F_pick]); top5["F"].append(best - max(truth[s] for s in f_order[:5]))
            # decomposition of F and of the truth on the same evaluation cells
            ci = {s: i for i, s in enumerate(cands)}; tj = {t: j for j, t in enumerate(targets)}
            Fm = np.zeros((len(cands), len(targets))); Tm = np.zeros_like(Fm); Mm = np.ones_like(Fm, bool)
            for (s, t), v in pr.items():
                Fm[ci[s], tj[t]] = v; Tm[ci[s], tj[t]] = y[(s, t)]
            _, af, _, gf = decompose(Fm, Mm); _, at, _, gt = decompose(Tm, Mm)
            ft = Fm - Fm.mean(0, keepdims=True)
            num += (gf ** 2).sum(); den += (ft ** 2).sum()
            gh_all.append(gf.ravel()); gt_all.append(gt.ravel())
        R.append(1 - num / den); P.append(np.corrcoef(np.concatenate(gh_all), np.concatenate(gt_all))[0, 1])
    print(f"\n[F, public table 5-fold, {n_t} targets x {len(seeds)} seeds]")
    print(f"  R (generality share of F scores) {np.mean(R):.3f} +- {np.std(R):.3f}")
    print(f"  P (corr of F compatibility with true compatibility) {np.mean(P):.3f} +- {np.std(P):.3f}")
    for kk in ["generalist", "F", "random"]:
        print(f"  top-1 selection loss  {kk:<10} {np.mean(loss[kk]):.3f}")
    for kk in ["generalist", "F"]:
        print(f"  top-5 re-evaluation   {kk:<10} {np.mean(top5[kk]):.3f}")
    print(f"  generalist pick = best in {best_match}/{n_t} targets")
    print(f"  F picks among the 5 most general policies of the full table ({', '.join(sorted(TOP5_ALL))}): {picks_top5}/{n_pick}")
    print(f"  F picks among the 5 most general policies of its own training cells: {picks}/{n_pick}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "SRSA/data/eval_transfer")
