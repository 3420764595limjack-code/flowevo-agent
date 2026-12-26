import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

CMLRA_REPO_ROOT = Path("/home/ll/lmy/tfe-gnn/TFE-GNN-main/pyg-TFE-GNN-class")


def _load_cmlra(repo_root: Path):
    repo_str = str(repo_root)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
    import cm_lra_tfegnn as cml
    from model_tfegnn_by_pyg import MixTemporalGNN

    return cml, MixTemporalGNN


def _default_recipe(args: argparse.Namespace) -> dict:
    return {
        "version": 1,
        "method": "cm_lra_alt_ridge",
        "adaptation": "lora",
        "selector": "kmeans",
        "cluster_weights": True,
        "classifier": "balanced_ridge",
        "train_objective": "alt_ridge",
        "budget_policy": "all",
        "replay_per_class": None,
        "replay_ratio": None,
        "lora_rank": args.lora_rank,
        "lora_alpha": float(args.lora_alpha),
        "lora_init": "pissa",
        "lora_target": "rnn",
        "rp_dim": 0,
        "rp_act": "relu",
        "feat_kd_beta": 0.0,
        "mem_compress": "subspace_int8",
        "mem_rank": args.channel_rank,
        "mem_time_rank": args.time_rank,
        "mem_codec_scope": "stage",
        "mem_sym_codec": "on",
        "alt_loss": "mse",
        "head_feat": "rnn",
        "ridge_lambda": 0.0,
        "train_scale": 8.0,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "eval_batch_size": 16,
        "lr": args.lr,
        "weight_decay": 1e-4,
        "optimizer": "Adam",
    }


def _eval_scores(model, feats: torch.Tensor, head_weight: torch.Tensor, head_bias: torch.Tensor | None, cml, device, head_feat: str) -> torch.Tensor:
    h = cml.extract_upper_features(model, feats, device, batch_size=64, head_feat=head_feat)
    w = head_weight.to(device).float()
    mat = w if w.shape[0] == h.shape[1] else w.T
    b = head_bias.to(device).float() if head_bias is not None else 0.0
    with torch.no_grad():
        return (h.to(device).float() @ mat + b).detach().cpu()


def _compute_metrics(scores: torch.Tensor, labels: torch.Tensor, old_classes: set[int], new_classes: set[int]) -> dict:
    preds = scores.argmax(dim=1)
    overall = float((preds == labels).float().mean().item())
    old_mask = torch.tensor([int(y) in old_classes for y in labels.tolist()], dtype=torch.bool)
    new_mask = torch.tensor([int(y) in new_classes for y in labels.tolist()], dtype=torch.bool)
    old_acc = float((preds[old_mask] == labels[old_mask]).float().mean().item()) if old_mask.any() else overall
    new_acc = float((preds[new_mask] == labels[new_mask]).float().mean().item()) if new_mask.any() else 0.0
    if old_mask.any() and new_classes:
        pred_new = torch.tensor([int(p) in new_classes for p in preds[old_mask].tolist()], dtype=torch.bool)
        old_to_new = float(pred_new.float().mean().item())
    else:
        old_to_new = 0.0
    return {
        "accuracy": overall,
        "old_acc": old_acc,
        "new_acc": new_acc,
        "old_to_new_error_rate": old_to_new,
    }


def _build_eval_pool(memory: dict, current: dict, codec: dict | None, cml, max_per_class: int = 90):
    xs, ys = [], []
    for cid in sorted(memory.keys()):
        dec = cml.decode_memory_features(memory[cid], codec)
        n = min(max_per_class, len(dec))
        xs.append(dec[:n])
        ys.append(torch.full((n,), int(cid), dtype=torch.long))
    for cid in sorted(current["labels"].unique().tolist()):
        mask = current["labels"] == cid
        f = current["features"][mask]
        n = min(max_per_class, len(f))
        xs.append(f[:n])
        ys.append(torch.full((n,), int(cid), dtype=torch.long))
    return torch.cat(xs, dim=0), torch.cat(ys, dim=0)


def _load_new_data(new_data_path: Path, old_seen: list[int]) -> dict:
    if new_data_path.suffix == ".npz":
        import numpy as np

        z = np.load(new_data_path, allow_pickle=False)
        sources = z["fusion_sources"].tolist() if "fusion_sources" in z else []
        indices = z["fusion_indices"].tolist() if "fusion_indices" in z else []
        if not sources or not indices:
            raise ValueError(
                f"Cluster manifest {new_data_path} lacks fusion_sources/fusion_indices for training."
            )
        cache: dict[str, torch.Tensor] = {}
        rows = []
        for src, idx in zip(sources, indices):
            if src not in cache:
                src_payload = torch.load(src, map_location="cpu", weights_only=False)
                cache[src] = src_payload["features"].to(torch.float32)
            rows.append(cache[src][int(idx)])
        feats = torch.stack(rows, dim=0)
        new_cid = max(old_seen, default=-1) + 1
        labels = torch.full((len(feats),), new_cid, dtype=torch.long)
        source_ids = torch.arange(len(feats), dtype=torch.long)
        return {"features": feats, "labels": labels, "source_ids": source_ids}

    new_payload = torch.load(new_data_path, map_location="cpu", weights_only=False)
    new_labels = new_payload["labels"].to(torch.long)
    source_ids = new_payload.get("source_ids")
    if source_ids is None:
        source_ids = torch.arange(len(new_labels), dtype=torch.long)
    else:
        source_ids = source_ids.to(torch.long)
    return {
        "features": new_payload["features"].to(torch.float32),
        "labels": new_labels,
        "source_ids": source_ids,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=CMLRA_REPO_ROOT)
    parser.add_argument("--base-delivery", type=Path, required=True)
    parser.add_argument("--base-memory", type=Path, required=True)
    parser.add_argument("--new-data", type=Path, required=True)
    parser.add_argument("--eval-data", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--channel-rank", type=int, default=64)
    parser.add_argument("--time-rank", type=int, default=10)
    parser.add_argument("--lora-rank", type=int, default=64)
    parser.add_argument("--lora-alpha", type=float, default=128.0)
    parser.add_argument("--embedding-size", type=int, default=64)
    parser.add_argument("--h-feats", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--downstream-dropout", type=float, default=0.2)
    args = parser.parse_args()

    t_start = time.perf_counter()
    cml, MixTemporalGNN = _load_cmlra(args.repo_root)
    device_arg = args.device.removeprefix("cuda:")
    device = cml.select_device(device_arg)
    torch.manual_seed(args.seed)
    recipe = _default_recipe(args)

    d_base = torch.load(args.base_delivery, map_location="cpu", weights_only=False)
    m_base = torch.load(args.base_memory, map_location="cpu", weights_only=False)

    base_stage = int(m_base["stage"])
    next_stage = base_stage + 1
    old_seen = [int(c) for c in d_base["seen_classes"]]
    old_set = set(old_seen)
    raw_current = _load_new_data(args.new_data, old_seen)
    holdout_new_x: torch.Tensor | None = None
    holdout_new_y: torch.Tensor | None = None
    if args.eval_data is None and args.new_data.suffix == ".npz" and len(raw_current["labels"]) >= 10:
        n_tot = len(raw_current["labels"])
        perm = torch.randperm(n_tot, generator=torch.Generator().manual_seed(args.seed))
        n_val = max(2, int(round(n_tot * 0.2)))
        val_i, tr_i = perm[:n_val], perm[n_val:]
        holdout_new_x = raw_current["features"][val_i]
        holdout_new_y = raw_current["labels"][val_i]
        current = {
            "features": raw_current["features"][tr_i],
            "labels": raw_current["labels"][tr_i],
            "source_ids": raw_current["source_ids"][tr_i],
        }
    else:
        current = raw_current
    new_labels = current["labels"]
    new_classes = sorted(int(c) for c in new_labels.unique().tolist())
    new_set = set(new_classes)
    next_seen = sorted(old_set | new_set)

    model = MixTemporalGNN(
        num_classes=len(old_seen),
        embedding_size=args.embedding_size,
        h_feats=args.h_feats,
        dropout=args.dropout,
        downstream_dropout=args.downstream_dropout,
    )
    model.load_state_dict(d_base["model_state"], strict=False)
    model = model.to(device).eval()

    codec = m_base.get("codec")
    memory = dict(m_base["classes"])
    rp_proj = d_base.get("rp_proj")

    if codec is not None and recipe["mem_codec_scope"] == "stage":
        codec = dict(codec)
        codec[next_stage] = cml.fit_subspace_codec(current["features"], recipe["mem_rank"], device)

    c_stage = 0 if recipe["mem_codec_scope"] == "s0" else next_stage
    if codec is not None:
        comp_cur = cml.compress_features_subspace(
            current["features"], codec[c_stage], time_rank=int(recipe["mem_time_rank"])
        )
        dec_cur = cml.decode_memory_features({"codec_stage": c_stage, "compressed": comp_cur}, codec)
        current_sym = {**current, "features": dec_cur}
    else:
        current_sym = current

    _, adapt_stats = cml.fit_representation_stage(
        model, memory, current_sym, next_seen, recipe, args.seed, next_stage, device, rp_proj=rp_proj, codec=codec
    )
    head_weight, ridge_stats = cml.solve_cluster_measure_ridge(
        model, memory, current_sym, next_seen, recipe, device, rp_proj=rp_proj, codec=codec
    )
    head_bias = None

    config_ns = SimpleNamespace(CLASS_ID_TO_RAW={c: c for c in next_seen})
    new_mem, _ = cml.select_cluster_measure_memory(
        current, config_ns, recipe, args.seed, next_stage, device, codec=codec
    )
    updated_memory = dict(memory)
    updated_memory.update(new_mem)

    if args.eval_data is not None and args.eval_data.exists():
        eval_payload = torch.load(args.eval_data, map_location="cpu", weights_only=False)
        eval_x = eval_payload["features"].to(torch.float32)
        eval_y = eval_payload["labels"].to(torch.long)
        eval_source = str(args.eval_data)
    elif holdout_new_x is not None and holdout_new_y is not None:
        old_x, old_y = _build_eval_pool(memory, {"features": holdout_new_x[:0], "labels": holdout_new_y[:0]}, codec, cml, max_per_class=90)
        eval_x = torch.cat([old_x, holdout_new_x], dim=0)
        eval_y = torch.cat([old_y, holdout_new_y], dim=0)
        eval_source = "heldout_20pct_new_plus_memory_old"
    else:
        eval_x, eval_y = _build_eval_pool(memory, current, codec, cml, max_per_class=90)
        eval_source = "fit_memory_slice"
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_eval = time.perf_counter()
    pre_scores = _eval_scores(model, eval_x, head_weight, head_bias, cml, device, recipe["head_feat"])
    if device.type == "cuda":
        torch.cuda.synchronize()
    measured_latency_ms = round(((time.perf_counter() - t_eval) * 1000.0) / max(1, len(eval_x)), 4)
    metrics = _compute_metrics(pre_scores, eval_y, old_set, new_set)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    delivery_path = args.out_dir / f"s{next_stage}_delivery.pt"
    memory_path = args.out_dir / f"s{next_stage}_memory.pt"

    cml.save_torch_atomic(
        {
            "kind": cml.DELIVERY_KIND,
            "stage": next_stage,
            "method": recipe["method"],
            "seen_classes": next_seen,
            "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "head_weight": head_weight.detach().cpu(),
            "head_bias": None,
            "rp_proj": rp_proj.detach().cpu() if rp_proj is not None else None,
            "bias": torch.zeros(len(next_seen), dtype=torch.float32),
        },
        delivery_path,
        overwrite=True,
    )
    cml.save_torch_atomic(
        {
            "kind": cml.MEMORY_KIND,
            "stage": next_stage,
            "codec": codec,
            "classes": updated_memory,
        },
        memory_path,
        overwrite=True,
    )

    reloaded = torch.load(delivery_path, map_location="cpu", weights_only=False)
    model_reload = MixTemporalGNN(
        num_classes=len(old_seen),
        embedding_size=args.embedding_size,
        h_feats=args.h_feats,
        dropout=args.dropout,
        downstream_dropout=args.downstream_dropout,
    )
    model_reload.load_state_dict(reloaded["model_state"], strict=False)
    model_reload = model_reload.to(device).eval()
    post_scores = _eval_scores(
        model_reload, eval_x, reloaded["head_weight"], reloaded["head_bias"], cml, device, recipe["head_feat"]
    )
    max_diff = float((pre_scores - post_scores).abs().max().item())
    reload_verified = max_diff <= 1e-5
    metrics["reload_verified"] = reload_verified
    metrics["reload_max_diff"] = max_diff
    metrics["latency_ms"] = measured_latency_ms
    metrics["eval_source"] = eval_source

    payload = {
        "stage": next_stage,
        "seen_classes": next_seen,
        "model_path": str(delivery_path),
        "memory_path": str(memory_path),
        "storage_bytes": int(cml.memory_logical_bytes(updated_memory, codec=codec)),
        "train_seconds": round(time.perf_counter() - t_start, 3),
        "trainable_params": int(adapt_stats.get("trainable_params", 0)),
        "adaptation": adapt_stats,
        "ridge": {k: v for k, v in ridge_stats.items() if isinstance(v, (int, float, str, bool))},
        "metrics": metrics,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False))


if __name__ == "__main__":
    main()
