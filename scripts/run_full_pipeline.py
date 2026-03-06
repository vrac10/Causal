"""Local full pipeline runner — for development/testing only.

For production runs use Modal:
  modal run --detach modal_jobs/modal_app.py
"""
import subprocess
import sys


def run_phase(script: str, extra_args: list = None):
    cmd = [sys.executable, script] + (extra_args or [])
    print(f"\n>>> Running: {' '.join(cmd)}")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"[FAILED] {script} exited with code {result.returncode}")
        sys.exit(1)
    print(f"[DONE] {script}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run full pipeline locally (dev mode)")
    parser.add_argument("--ffpp-root", type=str, default="data/ffpp")
    parser.add_argument("--checkpoint", type=str, default=None)
    args = parser.parse_args()

    common = []
    if args.checkpoint:
        common += ["--checkpoint", args.checkpoint]

    run_phase("scripts/phase1_setup.py", ["--ffpp-root", args.ffpp_root] + common)
    run_phase("scripts/phase2_patching.py", ["--ffpp-root", args.ffpp_root, "--num-pairs", "10"] + common)
    run_phase("scripts/phase3_taxonomy.py", ["--ffpp-root", args.ffpp_root, "--n-images", "5"] + common)
    run_phase("scripts/phase4_pruning.py", common)
    run_phase("scripts/phase5_evaluation.py", ["--ffpp-root", args.ffpp_root] + common)

    print("\n=== Full pipeline completed (local dev mode) ===")
