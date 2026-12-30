import argparse
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path

from .bench import benchmark, preflight
from .evolve import compare, evolve, fingerprint, write_json
from .remote import inventory

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="TensorFold Spark policy evolution")
    parser.add_argument("command", choices=["inventory", "smoke", "benchmark", "evolve", "audit", "rollback", "engine-check", "engine-evolve", "engine-restore"])
    parser.add_argument("--config", type=Path, default=ROOT / "domains/spark/config.json")
    parser.add_argument("--tasks", type=Path, default=ROOT / "domains/spark/workloads.json")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/spark")
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--proposer", choices=["llm", "grid"], default="llm")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    tasks = json.loads(args.tasks.read_text())
    if not 1 <= args.rounds <= 6 or not 2 <= args.repeats <= 5:
        parser.error("rounds must be 1..6 and repeats 2..5")
    args.out.mkdir(parents=True, exist_ok=True)
    # One local coordinator per physical pair, independent of output directory.
    lock_path = ROOT / "runs/spark-pair.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.command == "engine-evolve":
            from .engine_evolve import run_engine_evolution
            run_engine_evolution(cfg, tasks, args.out, args.rounds, args.repeats, args.proposer)
        elif args.command == "engine-restore":
            from .engine import recover
            recover(cfg, args.out)
        elif args.command == "engine-check":
            from .engine import EngineController
            with EngineController(cfg, args.out) as controller:
                controller.current = None  # Exercise real reload and rollback of identical settings.
                controller.apply(controller.baseline)
                result = benchmark(cfg, tasks["smoke"], cfg.get("engine_client_policy", cfg["baseline_policy"]))
                write_json(args.out / "engine-smoke.json", result)
                if result["faults"] or result["metrics"]["quality_pass_rate"] != 1:
                    raise RuntimeError("Reloaded engine failed smoke")
        elif args.command == "inventory":
            data = {"observed_at": datetime.now(timezone.utc).isoformat(), "nodes": inventory(cfg["hosts"])}
            write_json(args.out / "inventory.json", data)
        elif args.command == "smoke":
            data = preflight(cfg)
            result = benchmark(cfg, tasks["smoke"], cfg["baseline_policy"])
            write_json(args.out / "smoke.json", result)
            if result["faults"] or result["metrics"]["quality_pass_rate"] != 1:
                raise RuntimeError("Smoke failed")
            print(json.dumps(result["metrics"], indent=2))
        elif args.command == "benchmark":
            policy = json.loads(args.policy.read_text()) if args.policy else cfg["baseline_policy"]
            result = benchmark(cfg, tasks["train"], policy)
            write_json(args.out / "benchmark.json", result)
            print(json.dumps(result["metrics"], indent=2))
        elif args.command == "evolve":
            if (args.out / "audit").exists():
                raise RuntimeError("This run is sealed after final audit; use a new run and fresh test tasks")
            evolve(cfg, tasks, args.out, args.rounds, args.repeats, args.proposer)
        elif args.command == "audit":
            state = json.loads((args.out / "state.json").read_text())
            if state["fingerprint"] != fingerprint(cfg, tasks):
                raise RuntimeError("Run fingerprint mismatch")
            if (args.out / "audit").exists():
                raise RuntimeError("Final audit is one-shot; existing results preserved")
            (args.out / "audit").mkdir()
            result = compare(cfg, tasks["test"], state["baseline"], state["incumbent"],
                             args.out / "audit", args.repeats)
            print(json.dumps(result, indent=2))
        elif args.command == "rollback":
            state = json.loads((args.out / "state.json").read_text())
            write_json(args.out / "best_policy.json", state["baseline"])
            state["incumbent"] = state["baseline"]
            state["rolled_back_at"] = datetime.now(timezone.utc).isoformat()
            write_json(args.out / "state.json", state)
            print("Restored baseline scheduling policy; engine was not restarted")
    print(args.out)


if __name__ == "__main__":
    main()
