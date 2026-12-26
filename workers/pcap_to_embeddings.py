import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

CMLRA_REPO_ROOT = Path("/home/ll/lmy/tfe-gnn/TFE-GNN-main/pyg-TFE-GNN-class")


def _load_modules(repo_root: Path):
    repo_str = str(repo_root)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
    import cm_lra_tfegnn as cml
    from model_tfegnn_by_pyg import MixTemporalGNN
    from scapy.all import rdpcap  # type: ignore[import-untyped]
    from torch_geometric.data import Batch  # type: ignore[import-untyped]
    from utils_pyg import construct_graph, mask_sni_flow, remove

    return cml, MixTemporalGNN, rdpcap, Batch, construct_graph, mask_sni_flow, remove


def _extract_packet_bytes(
    pcap_path: Path,
    rdpcap: Any,
    mask_sni_flow: Any,
    remove_ip_port: Any,
    seq_len: int = 50,
    max_header_bytes: int = 64,
    max_payload_bytes: int = 256,
    enable_mask_sni: bool = True,
) -> tuple[list[list[int]], list[list[int]], int, dict[str, Any]]:
    pkts = rdpcap(str(pcap_path))
    total_pkts = len(pkts)
    raw_headers: list[list[int]] = []
    raw_payloads: list[list[int]] = []
    for pkt in pkts:
        raw_all = bytes(pkt)
        raw_pay = bytes(pkt["Raw"].load) if pkt.haslayer("Raw") else b""
        hdr_len = max(0, len(raw_all) - len(raw_pay))
        raw_headers.append([int(b) for b in raw_all[:hdr_len]])
        raw_payloads.append([int(b) for b in raw_pay])

    sni_report: dict[str, Any] = {"status": "disabled", "clienthellos": 0, "sni_entries": 0, "modified_bytes": 0}
    if enable_mask_sni and raw_headers:
        try:
            raw_headers, raw_payloads, sni_report = mask_sni_flow(raw_headers, raw_payloads, mask_value=0)
        except Exception as exc:
            sni_report = {"status": f"error:{exc}", "clienthellos": 0, "sni_entries": 0, "modified_bytes": 0}

    cleaned_headers = remove_ip_port(flow=[list(h) for h in raw_headers]) if raw_headers else []

    hdr_seq: list[list[int]] = []
    pay_seq: list[list[int]] = []
    for ch, rp in zip(cleaned_headers[:seq_len], raw_payloads[:seq_len]):
        hdr_seq.append(ch[:max_header_bytes] or [256])
        pay_seq.append(rp[:max_payload_bytes] or [256])
    while len(hdr_seq) < seq_len:
        hdr_seq.append([256])
        pay_seq.append([256])
    return hdr_seq, pay_seq, total_pkts, sni_report


def _to_pmi_graph(pkt_bytes: list[int], construct_graph: Any, w_size: int, k: int = 1):
    g = construct_graph(bytes=pkt_bytes, w_size=w_size, k=k)
    if g is None or getattr(g, "num_nodes", 0) == 0:
        g = construct_graph(bytes=[256], w_size=w_size, k=k)
    return g


def extract_sessions_to_embeddings(
    manifest_path: Path,
    delivery_path: Path,
    repo_root: Path = CMLRA_REPO_ROOT,
    device_str: str = "0",
    seq_len: int = 50,
    w_size: int = 5,
    batch_size: int = 8,
    max_flows: int | None = None,
    enable_mask_sni: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    cml, MixTemporalGNN, rdpcap, Batch, construct_graph, mask_sni_flow, remove_ip_port = _load_modules(repo_root)
    device = cml.select_device(device_str.removeprefix("cuda:"))

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sessions = manifest.get("sessions", [])
    if max_flows is not None:
        sessions = sessions[:max_flows]
    if not sessions:
        raise ValueError(f"No sessions found in {manifest_path}")

    delivery = torch.load(delivery_path, map_location="cpu", weights_only=False)
    seen_classes = [int(c) for c in delivery["seen_classes"]]
    model = MixTemporalGNN(
        num_classes=len(seen_classes),
        embedding_size=64,
        h_feats=128,
        dropout=0.2,
        downstream_dropout=0.2,
    )
    model.load_state_dict(delivery["model_state"], strict=False)
    model = model.to(device).eval()

    head_w = delivery["head_weight"].to(device).float()
    head_b = delivery["head_bias"].to(device).float() if delivery.get("head_bias") is not None else None

    flow_ids: list[str] = []
    flow_stats: list[dict[str, Any]] = []
    all_embs: list[np.ndarray] = []
    all_scores: list[np.ndarray] = []
    all_fusion: list[torch.Tensor] = []
    sni_summary = {"masked_flows": 0, "clienthellos": 0, "sni_entries": 0, "modified_bytes": 0, "errors": 0}

    for start in range(0, len(sessions), batch_size):
        chunk = sessions[start : start + batch_size]
        hdr_graphs: list[Any] = []
        pay_graphs: list[Any] = []
        for s in chunk:
            p_path = Path(s["pcap_path"])
            h_seq, p_seq, pkt_cnt, sni_rep = _extract_packet_bytes(
                p_path,
                rdpcap,
                mask_sni_flow,
                remove_ip_port,
                seq_len=seq_len,
                enable_mask_sni=enable_mask_sni,
            )
            if sni_rep.get("status") == "masked":
                sni_summary["masked_flows"] += 1
            elif str(sni_rep.get("status", "")).startswith("error:"):
                sni_summary["errors"] += 1
            sni_summary["clienthellos"] += int(sni_rep.get("clienthellos", 0))
            sni_summary["sni_entries"] += int(sni_rep.get("sni_entries", 0))
            sni_summary["modified_bytes"] += int(sni_rep.get("modified_bytes", 0))
            for hb, pb in zip(h_seq, p_seq):
                hdr_graphs.append(_to_pmi_graph(hb, construct_graph, w_size))
                pay_graphs.append(_to_pmi_graph(pb, construct_graph, w_size))
            flow_ids.append(f"stream_{int(s['stream_id']):06d}")
            flow_stats.append(
                {
                    "packet_count": int(s.get("packet_count", pkt_cnt)),
                    "is_empty": bool(s.get("is_empty", pkt_cnt == 0)),
                    "is_truncated": bool(s.get("is_truncated", pkt_cnt > 10000)),
                }
            )

        hb = Batch.from_data_list(hdr_graphs).to(device)
        pb = Batch.from_data_list(pay_graphs).to(device)
        with torch.inference_mode(), torch.backends.cudnn.flags(enabled=False):
            f_out = model.forward_fusion_sequence(hb, pb)
            fusion_seq = f_out["fusion_seq"]
            u_out = model.forward_features_from_fusion(fusion_seq)
            h = cml.select_head_features(u_out, "rnn", None, "relu")
            mat = head_w if head_w.shape[0] == h.shape[1] else head_w.T
            sc = h.float() @ mat + (head_b if head_b is not None else 0.0)
        all_embs.append(h.detach().cpu().numpy().astype(np.float32))
        all_scores.append(sc.detach().cpu().numpy().astype(np.float32))
        all_fusion.append(fusion_seq.detach().cpu().to(torch.float32))

    return {
        "embs": np.vstack(all_embs),
        "scores": np.vstack(all_scores),
        "fusion_seq": torch.cat(all_fusion, dim=0),
        "flow_ids": flow_ids,
        "flow_stats": flow_stats,
        "sni_mask_summary": sni_summary,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build dual-branch PMI graphs from split TLS PCAP sessions and extract CM-LRA embeddings."
    )
    parser.add_argument("--manifest", type=Path, required=True, help="manifest.json from pcap_to_tls_sessions.py")
    parser.add_argument("--delivery", type=Path, required=True, help="CM-LRA delivery checkpoint (e.g. s0_delivery.pt)")
    parser.add_argument("--output-npz", type=Path, required=True, help="Output .npz path for embeddings and scores")
    parser.add_argument("--output-fusion-pt", type=Path, default=None, help="Optional fusion_seq .pt for incremental update")
    parser.add_argument("--repo-root", type=Path, default=CMLRA_REPO_ROOT)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--seq-len", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-flows", type=int, default=None)
    parser.add_argument("--post-predict", type=str, default=None, help="Optional FastAPI /predict URL")
    parser.add_argument("--batch-id", type=str, default="pcap_live_batch")
    parser.add_argument("--no-mask-sni", action="store_true", help="Disable TLS ClientHello SNI zero-masking")
    args = parser.parse_args()

    out = extract_sessions_to_embeddings(
        manifest_path=args.manifest,
        delivery_path=args.delivery,
        repo_root=args.repo_root,
        device_str=args.device,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        max_flows=args.max_flows,
        enable_mask_sni=not args.no_mask_sni,
    )

    args.output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.output_npz,
        embs=out["embs"],
        scores=out["scores"],
        flow_ids=np.array(out["flow_ids"]),
    )
    if args.output_fusion_pt is not None:
        args.output_fusion_pt.parent.mkdir(parents=True, exist_ok=True)
        fusion_abs = str(args.output_fusion_pt.resolve())
        torch.save(
            {
                "features": out["fusion_seq"],
                "labels": torch.full((len(out["flow_ids"]),), -1, dtype=torch.long),
                "source_ids": torch.arange(len(out["flow_ids"]), dtype=torch.long),
            },
            args.output_fusion_pt,
        )
        for idx, st_row in enumerate(out["flow_stats"]):
            st_row["fusion_source"] = fusion_abs
            st_row["fusion_idx"] = idx

    summary: dict[str, Any] = {
        "flows": len(out["flow_ids"]),
        "emb_shape": list(out["embs"].shape),
        "score_shape": list(out["scores"].shape),
        "sni_mask_summary": out["sni_mask_summary"],
        "elapsed_seconds": out["elapsed_seconds"],
        "output_npz": str(args.output_npz),
    }

    if args.post_predict:
        import urllib.request

        body = json.dumps(
            {
                "batch_id": args.batch_id,
                "embeddings": out["embs"].tolist(),
                "scores": out["scores"].tolist(),
                "flow_ids": out["flow_ids"],
                "flow_stats": out["flow_stats"],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            args.post_predict,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            summary["predict_response"] = json.loads(resp.read().decode("utf-8"))

    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
