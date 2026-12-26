import argparse
import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agents.flowevo_agent.graph import FlowEvoAgent
from flowevo.config import settings
from flowevo.engine import CMLRAEngine
from flowevo.store import FlowEvoStore


async def run_once(
    engine: CMLRAEngine,
    unknown_threshold: float,
    min_quarantine: int,
    dry_run: bool = False,
) -> bool:
    health = engine.get_traffic_health("auto_poll")
    should_trigger = health.preprocessing_anomaly or (
        health.unknown_ratio >= unknown_threshold and health.quarantine_size >= min_quarantine
    )
    print(
        f"[AutoTrigger] version={health.model_version} total={health.total_flows} "
        f"unknown_ratio={health.unknown_ratio*100:.2f}% quarantine={health.quarantine_size} "
        f"fault={health.preprocessing_anomaly} -> trigger={should_trigger}"
    )
    if not should_trigger or dry_run:
        return should_trigger

    agent = FlowEvoAgent()
    await agent.load()
    graph = agent.get_graph()
    result = await graph.ainvoke({"messages": []})
    print(
        f"[AutoTrigger] triage={result.get('triage_decision')} "
        f"action={result.get('final_action')}"
    )
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--interval-seconds", type=float, default=60.0)
    parser.add_argument("--unknown-threshold", type=float, default=0.05)
    parser.add_argument("--min-quarantine", type=int, default=20)
    parser.add_argument("--cooldown-seconds", type=float, default=300.0)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    store = FlowEvoStore(settings.SQLITE_PATH)
    engine = CMLRAEngine(settings, store)
    last_trigger = 0.0

    while True:
        now = time.monotonic()
        if (now - last_trigger) >= args.cooldown_seconds:
            triggered = asyncio.run(
                run_once(engine, args.unknown_threshold, args.min_quarantine, dry_run=args.dry_run)
            )
            if triggered and not args.dry_run:
                last_trigger = now
        else:
            remain = round(args.cooldown_seconds - (now - last_trigger), 1)
            print(f"[AutoTrigger] In cooldown ({remain}s remaining)")
        if args.once:
            break
        time.sleep(args.interval_seconds)


if __name__ == "__main__":
    main()
