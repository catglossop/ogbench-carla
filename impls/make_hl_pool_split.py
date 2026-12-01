"""Train/val split of finished HARP runs' CAST-relabel HL windows, for train_hl_offline_ddp.py.

    python3 impls/make_hl_pool_split.py --counts .scratch/harp_counts.json --out <split.json> \
        --val_frac 0.1 [--holdout_routes r1,r2]

Per route, ~val_frac of the non-empty window dirs (at least 1, seeded) go to "val"; windows, not
samples, are held out so the near-duplicate frames of one window never straddle the split. Routes in
--holdout_routes go wholly to "val_routes_heldout" (not trained on at all, still validated).
"""
import argparse
import json
import random
from pathlib import Path

SWEEPS = {
    "b2d": Path("/raid/users/cglossop/sweeps/b2dsteervla_simlingo_fixedcarla_kl005_seed0/OGBench-CARLA/b2dsteervla_simlingo_fixedcarla_kl005_seed0"),
    "f2d": Path("/raid/users/cglossop/sweeps/f2dsteervla_simlingo_fixedcarla_kl005_seed0/OGBench-CARLA/f2dsteervla_simlingo_fixedcarla_kl005_seed0"),
}

ap = argparse.ArgumentParser()
ap.add_argument("--counts", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--val_frac", type=float, default=0.1)
ap.add_argument("--holdout_routes", default="")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
hold = set(filter(None, a.holdout_routes.split(",")))
rng = random.Random(a.seed)
split = {"train": {}, "val": {}, "n_samples": {"train": {}, "val": {}}, "holdout_routes": sorted(hold),
         "source_runs": {}}
for row in json.loads(Path(a.counts).read_text()):
    run = SWEEPS[row["bench"]] / row["run"]
    split["source_runs"][row["route"]] = str(run)
    wins = []
    for m in sorted((run / "cast_relabel_hl_dataset").glob("*/hl_samples.json")):
        n = len(json.loads(m.read_text())["samples"])
        if n:
            wins.append((str(m.parent), n))
    if row["route"] in hold:
        tr, va = [], wins
    else:
        k = max(1, round(a.val_frac * len(wins)))
        idx = set(rng.sample(range(len(wins)), k))
        tr = [w for i, w in enumerate(wins) if i not in idx]
        va = [w for i, w in enumerate(wins) if i in idx]
    for part, ws in (("train", tr), ("val", va)):
        if ws:
            split[part][row["route"]] = [w for w, _ in ws]
            split["n_samples"][part][row["route"]] = sum(n for _, n in ws)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(split, indent=1))
for part in ("train", "val"):
    ns = split["n_samples"][part]
    print(part, "routes", len(ns), "windows", sum(len(v) for v in split[part].values()), "samples", sum(ns.values()))
print("smallest val:", sorted(split["n_samples"]["val"].items(), key=lambda x: x[1])[:5])
