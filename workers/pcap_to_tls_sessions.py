import argparse
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any


def _require_tshark() -> str:
    tshark = shutil.which("tshark")
    if not tshark:
        raise FileNotFoundError("tshark not found in PATH. Install Wireshark CLI tools first.")
    return tshark


def scan_streams_single_pass(
    tshark: str,
    pcap_path: Path,
    display_filter: str,
) -> tuple[list[int], dict[int, int]]:
    tls_cmd = [
        tshark,
        "-r",
        str(pcap_path),
        "-Y",
        display_filter,
        "-T",
        "fields",
        "-e",
        "tcp.stream",
    ]
    count_cmd = [
        tshark,
        "-r",
        str(pcap_path),
        "-T",
        "fields",
        "-e",
        "tcp.stream",
    ]
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_tls = pool.submit(subprocess.run, tls_cmd, capture_output=True, text=True, check=False)
        f_cnt = pool.submit(subprocess.run, count_cmd, capture_output=True, text=True, check=False)
        p_tls = f_tls.result()
        p_cnt = f_cnt.result()

    if p_tls.returncode != 0:
        raise RuntimeError(f"tshark TLS scan failed: {p_tls.stderr.strip()}")
    if p_cnt.returncode != 0:
        raise RuntimeError(f"tshark count scan failed: {p_cnt.stderr.strip()}")

    tls_ids: set[int] = set()
    for line in p_tls.stdout.splitlines():
        for part in line.strip().split(","):
            part = part.strip()
            if part.isdigit():
                tls_ids.add(int(part))

    counts: Counter[int] = Counter()
    for line in p_cnt.stdout.splitlines():
        for part in line.strip().split(","):
            part = part.strip()
            if part.isdigit():
                counts[int(part)] += 1

    return sorted(tls_ids), dict(counts)


def _export_one_stream(
    tshark: str,
    input_pcap: Path,
    stream_id: int,
    out_pcap: Path,
) -> tuple[int, Path]:
    cmd = [
        tshark,
        "-r",
        str(input_pcap),
        "-Y",
        f"tcp.stream == {stream_id}",
        "-w",
        str(out_pcap),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"tshark export failed for stream {stream_id}: {proc.stderr.strip()}")
    return stream_id, out_pcap


def split_tls_sessions(
    input_pcap: Path,
    output_dir: Path,
    display_filter: str = "tls",
    min_packets: int = 1,
    max_packets: int = 10000,
    max_streams: int | None = None,
    workers: int | None = None,
) -> dict[str, Any]:
    tshark = _require_tshark()
    if not input_pcap.exists():
        raise FileNotFoundError(f"Input PCAP not found: {input_pcap}")

    output_dir.mkdir(parents=True, exist_ok=True)
    stream_ids, counts = scan_streams_single_pass(tshark, input_pcap, display_filter)
    if max_streams is not None:
        stream_ids = stream_ids[:max_streams]

    empty_count = 0
    truncated_count = 0
    export_targets: list[tuple[int, Path, int, bool]] = []

    for sid in stream_ids:
        pkt_count = int(counts.get(sid, 0))
        if pkt_count < min_packets:
            empty_count += 1
            continue
        is_truncated = pkt_count > max_packets
        if is_truncated:
            truncated_count += 1
        out_pcap = output_dir / f"stream_{sid:06d}.pcap"
        export_targets.append((sid, out_pcap, pkt_count, is_truncated))

    max_w = workers or min(8, max(2, (os.cpu_count() or 4)))
    if export_targets:
        with ThreadPoolExecutor(max_workers=max_w) as pool:
            futures = [
                pool.submit(_export_one_stream, tshark, input_pcap, sid, out_pcap)
                for sid, out_pcap, _, _ in export_targets
            ]
            for fut in futures:
                fut.result()

    sessions = [
        {
            "stream_id": sid,
            "pcap_path": str(out_pcap),
            "packet_count": pkt_count,
            "is_empty": False,
            "is_truncated": is_truncated,
        }
        for sid, out_pcap, pkt_count, is_truncated in export_targets
    ]

    total = len(stream_ids)
    manifest: dict[str, Any] = {
        "input_pcap": str(input_pcap),
        "display_filter": display_filter,
        "min_packets": min_packets,
        "max_packets": max_packets,
        "workers": max_w,
        "total_tls_streams": total,
        "kept_streams": len(sessions),
        "empty_flows": empty_count,
        "truncated_flows": truncated_count,
        "empty_flow_rate": round(empty_count / max(1, total), 4),
        "truncated_rate": round(truncated_count / max(1, total), 4),
        "sessions": sessions,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Filter TLS sessions and split PCAP by tcp.stream using parallel tshark."
    )
    parser.add_argument("--input", type=Path, required=True, help="Raw input .pcap/.pcapng file")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for per-session .pcap files")
    parser.add_argument("--display-filter", type=str, default="tls", help="TShark display filter (default: tls)")
    parser.add_argument("--min-packets", type=int, default=1, help="Filter out flows with fewer packets")
    parser.add_argument("--max-packets", type=int, default=10000, help="Flag flows exceeding packet limit")
    parser.add_argument("--max-streams", type=int, default=None, help="Optional cap on exported streams")
    parser.add_argument("--workers", type=int, default=None, help="Parallel tshark export workers")
    args = parser.parse_args()

    try:
        manifest = split_tls_sessions(
            input_pcap=args.input,
            output_dir=args.output_dir,
            display_filter=args.display_filter,
            min_packets=args.min_packets,
            max_packets=args.max_packets,
            max_streams=args.max_streams,
            workers=args.workers,
        )
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)

    print(
        json.dumps(
            {
                "total_tls_streams": manifest["total_tls_streams"],
                "kept_streams": manifest["kept_streams"],
                "empty_flows": manifest["empty_flows"],
                "truncated_flows": manifest["truncated_flows"],
                "empty_flow_rate": manifest["empty_flow_rate"],
                "truncated_rate": manifest["truncated_rate"],
                "workers": manifest["workers"],
                "manifest": str(args.output_dir / "manifest.json"),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
