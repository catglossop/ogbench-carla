"""Multi-GPU offline pooled HL training for the SimLingo SteerVLA HL, with per-route validation loss.

Pools the CAST-relabel HL samples of many finished HARP runs and trains ONE high-level policy from the
base HL checkpoint, data-parallel over several GPUs (torchrun, one process per GPU):

  * Batches: each rank draws its own `batch_size / world` rows with the online HL sampler
    (vlas.hl_pool_sampling) -- `hl_online_weight` online vs SimLingo replay, an equal online share per
    route (one pool per route dir; the order of route pools is shuffled every draw so rounding does not
    favour the same routes), and within each route the online `hl_online_bad_fraction` /
    `hl_online_precursor_fraction` split with replay backfill. A fresh batch every grad step.
  * Step: per-rank grads on `hl_micro_batch_size` micro-batches (same loss as SimLingoSteerVLAActor
    .update_hl, incl. the k3 KL to the frozen base HL), all-reduced (mean) across ranks, clipped, one
    AdamW step on the fp32 master weights. LR: `--lr` with a linear warmup over `--warmup_steps`.
  * Validation: every `--val_every` steps (and at step 0) the token-mean CE of every held-out route's
    samples (subtask tokens, as in training), split across ranks; logged per route and averaged.
  * Checkpoints: `<out_dir>/checkpoints/<step>/pytorch_model.bin + .hydra/` every `--ckpt_every` steps.

The train/val split is made by `--split` (one JSON: {"train": {route: [window dirs]}, "val": {...}});
this script builds `<out_dir>/pool_{train,val}/<route>/<window>` symlinks from it.

Usage (4 GPUs):
    CUDA_VISIBLE_DEVICES=0,1,2,3 .venv/bin/torchrun --standalone --nproc_per_node=4 \
        impls/train_hl_offline_ddp.py --split=<split.json> --out_dir=<dir> --source_cfg_run=<harp run dir> \
        --batch_size=384 --micro_batch=24 --steps=1000 --lr=1e-4 --ckpt_every=100 --val_every=50 \
        --wandb_group=<group>
"""

import json
import math
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from absl import app, flags

FLAGS = flags.FLAGS
flags.DEFINE_string("split", "", "JSON {train: {route: [window dirs]}, val: {route: [window dirs]}}.")
flags.DEFINE_string("out_dir", "", "Output dir (pools, checkpoints, logs).")
flags.DEFINE_string("source_cfg_run", "", "A HARP run dir whose flags.json agent.steervla is the HL recipe.")
flags.DEFINE_integer("batch_size", 384, "Global batch (rows per optimizer step, all ranks).")
flags.DEFINE_integer("micro_batch", 24, "Rows per forward/backward on one GPU.")
flags.DEFINE_integer("steps", 1000, "Optimizer steps.")
flags.DEFINE_float("lr", 1e-4, "Peak learning rate.")
flags.DEFINE_integer("warmup_steps", 25, "Linear LR warmup steps.")
flags.DEFINE_integer("ckpt_every", 100, "Checkpoint every N steps (and the last step).")
flags.DEFINE_integer("val_every", 50, "Validation every N steps (and step 0 and the last step).")
flags.DEFINE_integer("seed", 0, "Base seed (rank r uses seed*1000+r).")
flags.DEFINE_string("wandb_project", "OGBench-CARLA", "wandb project.")
flags.DEFINE_string("wandb_group", "pooled_hl_all", "wandb group (<=64 chars).")
flags.DEFINE_string("run_name", "", "wandb run name (default: out_dir basename).")


def build_pools(split, out):
    for part in ("train", "val"):
        root = out / f"pool_{part}"
        for route, wins in split[part].items():
            rd = root / route
            rd.mkdir(parents=True, exist_ok=True)
            for w in wins:
                link = rd / Path(w).name
                if not link.exists():
                    link.symlink_to(w, target_is_directory=True)
    return out / "pool_train", out / "pool_val"


def main(_):
    import numpy as np
    import torch
    import torch.distributed as dist

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local)
    seed = FLAGS.seed * 1000 + rank
    np.random.seed(seed); random.seed(seed); torch.manual_seed(seed)
    assert FLAGS.batch_size % world == 0 and (FLAGS.batch_size // world) % FLAGS.micro_batch == 0, \
        "batch_size must split into world x k x micro_batch"
    local_bs = FLAGS.batch_size // world

    out = Path(FLAGS.out_dir)
    split = json.loads(Path(FLAGS.split).read_text())
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        build_pools(split, out)
    dist.barrier()
    train_root, val_root = out / "pool_train", out / "pool_val"

    cfg = json.loads((Path(FLAGS.source_cfg_run) / "flags.json").read_text())["agent"]["steervla"]
    cfg.update(load_trainable_params=True, hl_dataset_dir=str(train_root), hl_update_every=1,
               training_gpu_rank=local, hl_training_gpu_rank=local, hl_lr=FLAGS.lr,
               hl_micro_batch_size=FLAGS.micro_batch, hl_update_batch_size=local_bs)

    from vlas.simlingo_steervla import create_simlingo_steervla_sample_fn

    _, actor = create_simlingo_steervla_sample_fn(cfg, {}, training_gpu_rank=local)
    actor.hl_online_balance_subdirs = True
    actor._dump_hl_batch = lambda *a, **k: None
    orig_pools = actor._hl_pools

    def shuffled_pools():
        ps = orig_pools()
        online = [p for p in ps if p.get("kind") == "online"]
        rest = [p for p in ps if p.get("kind") != "online"]
        np.random.shuffle(online)
        return online + rest

    actor._hl_pools = shuffled_pools

    # Per route the online share is only ~1-2 rows per rank, and the sampler rounds
    # bad_fraction*cnt / precursor_fraction*n_bad deterministically -- with 0.9 that always gives
    # 1 BAD + 0 GOOD, so GOOD rows would never be drawn. Stochastic rounding keeps the expected
    # batch at the online-training ratios (bad 0.9, of which precursor 2/3).
    orig_order = actor._order_online_entries

    def sround(x):
        return int(math.floor(x) + (np.random.random() < x - math.floor(x)))

    def stochastic_order(entries, cnt, bad_fraction, precursor_fraction=-1.0):
        if cnt <= 0 or bad_fraction < 0:
            return orig_order(entries, cnt, bad_fraction, precursor_fraction)
        k = sround(bad_fraction * cnt)
        pf = precursor_fraction
        if pf >= 0 and k > 0:
            pf = sround(pf * k) / k
        return orig_order(entries, cnt, k / cnt, pf)

    actor._order_online_entries = stochastic_order
    model, dev = actor.hl.model, actor.hl_device
    params, masters, opt = actor._hl_params, actor._hl_master, actor._hl_optimizer
    ref = actor._hl_ref_model

    # Validation sets: every held-out route's records, read once.
    val_routes = sorted(split["val"])
    mine = val_routes[rank::world]
    val_recs = {}
    for r in mine:
        ents = actor._scan_pool({"dir": val_root / r, "name": "online", "weight": 1.0, "kind": "online"})
        recs = [x for x in (actor._read_hl_record(e) for e in ents) if x is not None]
        val_recs[r] = recs
    n_val = torch.tensor([sum(len(v) for v in val_recs.values())], device=dev)
    dist.all_reduce(n_val)

    def validate():
        model.eval()
        res = {}
        with torch.no_grad():
            for r, recs in val_recs.items():
                tot_l, tot_t = 0.0, 0.0
                for i in range(0, len(recs), FLAGS.micro_batch):
                    ex, _ = actor._build_hl_example(recs[i:i + FLAGS.micro_batch])
                    ld, _ = model.forward_loss(ex, per_sample=True)
                    tl, tm = ld["language_loss"]
                    tot_l += float((tl.float() * tm.float()).sum()); tot_t += float(tm.float().sum())
                res[r] = (tot_l, tot_t, len(recs))
        gathered = [None] * world
        dist.all_gather_object(gathered, res)
        allres = {k: v for g in gathered for k, v in g.items()}
        return {r: (l / t if t else float("nan"), n) for r, (l, t, n) in allres.items()}

    wb = None
    if rank == 0:
        import wandb
        wb = wandb.init(project=FLAGS.wandb_project, group=FLAGS.wandb_group, name=FLAGS.run_name or out.name,
                        mode=os.environ.get("WANDB_MODE", "online"),
                        config={"global_batch": FLAGS.batch_size, "micro_batch": FLAGS.micro_batch, "world": world,
                                "steps": FLAGS.steps, "lr": FLAGS.lr, "warmup_steps": FLAGS.warmup_steps,
                                "kl_coef": actor.hl_kl_coef, "online_weight": actor.hl_online_weight,
                                "bad_fraction": actor.hl_online_bad_fraction,
                                "precursor_fraction": actor.hl_online_precursor_fraction,
                                "train_routes": len(split["train"]), "val_routes": len(val_routes),
                                "train_windows": sum(len(v) for v in split["train"].values()),
                                "val_windows": sum(len(v) for v in split["val"].values()),
                                "val_samples": int(n_val.item()), "base_hl": cfg["hl_checkpoint"]})
        (out / "train_manifest.json").write_text(json.dumps({"flags": {k: getattr(FLAGS, k) for k in (
            "batch_size", "micro_batch", "steps", "lr", "warmup_steps", "ckpt_every", "val_every", "seed")},
            "steervla": cfg, "world": world, "val_samples": int(n_val.item())}, indent=2, default=str))
        log_f = open(out / "train_log.jsonl", "a")

    def log_val(step):
        v = validate()
        if rank == 0:
            m = {f"val_route/{r}": l for r, (l, _) in v.items()}
            ls = [l for l, _ in v.values() if not math.isnan(l)]
            b2d = [l for r, (l, _) in v.items() if not r.startswith("generalization-") and not math.isnan(l)]
            f2d = [l for r, (l, _) in v.items() if r.startswith("generalization-") and not math.isnan(l)]
            m.update({"val/loss_route_mean": float(np.mean(ls)), "val/loss_b2d_mean": float(np.mean(b2d)),
                      "val/loss_f2d_mean": float(np.mean(f2d))})
            wb.log(m, step=step)
            log_f.write(json.dumps({"step": step, "val": {r: l for r, (l, _) in v.items()}}) + "\n"); log_f.flush()
            print(f"[ddp] step {step} val mean {m['val/loss_route_mean']:.4f} "
                  f"(b2d {m['val/loss_b2d_mean']:.4f}, f2d {m['val/loss_f2d_mean']:.4f})", flush=True)

    log_val(0)
    for step in range(1, FLAGS.steps + 1):
        t0 = time.time()
        lr = FLAGS.lr * min(1.0, step / max(1, FLAGS.warmup_steps))
        for g in opt.param_groups:
            g["lr"] = lr
        recs = actor._load_hl_batch(local_bs)
        model.train()
        micro = [recs[i:i + FLAGS.micro_batch] for i in range(0, len(recs), FLAGS.micro_batch)]
        built = [actor._build_hl_example(c) for c in micro]
        total_tokens = sum(n for _, n in built)
        n_rows = sum(int(ex.driving_input.camera_images.shape[0]) for ex, _ in built)
        step_loss, kl_sum = 0.0, 0.0
        for ex, _ in built:
            ld, _ = model.forward_loss(ex, per_sample=True)
            tl, tm = ld["language_loss"]
            tl, tm = tl.float(), tm.float()
            msum = (tl * tm).sum()
            obj = msum / total_tokens
            if ref is not None:
                ntok = tm.sum(-1).clamp(min=1.0)
                ce_t = (tl * tm).sum(-1) / ntok
                with torch.no_grad():
                    rd, _ = ref.forward_loss(ex, per_sample=True)
                    ce_r = (rd["language_loss"][0].float() * tm).sum(-1) / ntok
                lr_ = ce_r - ce_t
                kl = torch.exp(-lr_) + lr_ - 1.0
                w = float(ce_t.shape[0]) / n_rows
                if actor.hl_kl_coef > 0:
                    obj = obj + actor.hl_kl_coef * kl.mean() * w
                kl_sum += float(kl.detach().mean()) * w
            obj.backward()
            step_loss += float(msum.detach()) / total_tokens
        for p, mw in zip(params, masters):
            mw.grad = torch.zeros_like(mw) if p.grad is None else p.grad.detach().float()
            p.grad = None
        flat = torch.cat([mw.grad.reshape(-1) for mw in masters])
        dist.all_reduce(flat)
        flat /= world
        off = 0
        for mw in masters:
            n = mw.numel(); mw.grad.copy_(flat[off:off + n].view_as(mw)); off += n
        gn = float(torch.nn.utils.clip_grad_norm_(masters, actor.hl_grad_clip))
        opt.step(); opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            for p, mw in zip(params, masters):
                p.copy_(mw.to(p.dtype))
        onl = [r for r in recs if r["pool"] == "online"]
        n_dir = sum(1 for r in onl if r.get("label") == "BAD" and r.get("credit_source") != "precursor")
        n_pre = sum(1 for r in onl if r.get("label") == "BAD" and r.get("credit_source") == "precursor")
        stats = torch.tensor([step_loss, kl_sum, len(onl), total_tokens, n_dir, n_pre, len(onl) - n_dir - n_pre],
                             device=dev, dtype=torch.float64)
        dist.all_reduce(stats)
        dt = time.time() - t0
        if rank == 0:
            rec = {"step": step, "train/loss": stats[0].item() / world, "train/kl_to_ref": stats[1].item() / world,
                   "train/online_rows": stats[2].item(), "train/tokens": stats[3].item(), "train/grad_norm": gn,
                   "batch/bad_direct": stats[4].item(), "batch/bad_precursor": stats[5].item(),
                   "batch/good_or_unlabeled": stats[6].item(),
                   "batch/replay": FLAGS.batch_size - stats[2].item(),
                   "train/lr": lr, "train/step_seconds": dt,
                   "train/mem_peak_gb": torch.cuda.max_memory_allocated(dev) / 1e9}
            wb.log(rec, step=step)
            log_f.write(json.dumps(rec) + "\n"); log_f.flush()
            if step % 10 == 0 or step == 1:
                print(f"[ddp] step {step} loss {rec['train/loss']:.4f} kl {rec['train/kl_to_ref']:.3f} "
                      f"gn {gn:.2f} lr {lr:.2e} online {int(stats[2].item())}/{FLAGS.batch_size} (dir {int(stats[4].item())} pre {int(stats[5].item())} good {int(stats[6].item())}) {dt:.1f}s "
                      f"peak {rec['train/mem_peak_gb']:.0f}GB", flush=True)
        if step % FLAGS.val_every == 0 or step == FLAGS.steps:
            log_val(step)
        if (step % FLAGS.ckpt_every == 0 or step == FLAGS.steps) and rank == 0:
            actor.save_checkpoint(out / "checkpoints", step=step, keep_last=0)
        dist.barrier()
    if rank == 0:
        wb.finish()
    dist.destroy_process_group()


if __name__ == "__main__":
    app.run(main)
