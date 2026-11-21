"""
Master runner script to execute all project milestones in sequence:
1. Run Unit Tests (Validates custom LoRALinear math & merging)
2. Benchmark Inference Latency (Verifies zero-overhead weight merging)
3. Train Full Fine-Tuning Baseline
4. Train LoRA Fine-Tuning (r=8, alpha=8)
5. Run Rank Ablation Sweep (r in [1, 2, 4, 8, 16])
6. Compute Grassmann SVD Subspace Similarity & Plot Heatmaps
"""
import argparse
import os
import subprocess
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_command(cmd, desc):
    print(f"\n{'='*70}")
    print(f"STEP: {desc}")
    print(f"COMMAND: {' '.join(cmd)}")
    print(f"{'='*70}\n")
    res = subprocess.run(cmd, cwd=PROJECT_ROOT)
    if res.returncode != 0:
        print(f"[ERROR] Step '{desc}' failed with exit code {res.returncode}")
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description="Master runner for LoRA project.")
    parser.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=["tests", "latency", "ft", "lora", "ablation", "subspace", "all"],
        help="Experiment stage to execute.",
    )
    parser.add_argument("--task", type=str, default="mrpc", choices=["mrpc", "sst2"])
    parser.add_argument("--python_exec", type=str, default=sys.executable, help="Python executable to use")
    args = parser.parse_args()

    py = args.python_exec

    # 1. Unit Tests
    if args.stage in ["tests", "all"]:
        success = run_command([py, "-m", "unittest", "tests.test_lora"], "Running Unit Tests on LoRALinear")
        if not success and args.stage != "all":
            sys.exit(1)

    # 2. Latency Benchmark
    if args.stage in ["latency", "all"]:
        run_command([py, "scripts/benchmark_latency.py"], "Benchmarking Single-Batch Inference Latency")

    # 3. Full Fine-Tuning Baseline
    if args.stage in ["ft", "all"]:
        run_command([py, "scripts/train.py", "--task", args.task, "--mode", "full", "--epochs", "5"], f"Full Fine-Tuning Baseline on {args.task.upper()}")

    # 4. LoRA Fine-Tuning
    if args.stage in ["lora", "all"]:
        run_command([py, "scripts/train.py", "--task", args.task, "--mode", "lora", "--rank", "8", "--alpha", "8", "--epochs", "5"], f"LoRA Fine-Tuning (r=8) on {args.task.upper()}")

    # 5. Rank Ablation Sweep
    if args.stage in ["ablation", "all"]:
        run_command([py, "scripts/rank_ablation.py", "--task", args.task, "--ranks", "1", "2", "4", "8", "16", "--epochs", "5"], f"Rank Ablation Sweep on {args.task.upper()}")

    # 6. Grassmann Subspace Analysis
    if args.stage in ["subspace", "all"]:
        run_command([py, "scripts/analyze_subspace.py", "--rank1", "8", "--rank2", "16"], "SVD Grassmann Subspace Similarity Analysis")

    print(f"\n{'='*70}")
    print("Project Execution Finished! Check the 'results/' folder for outputs.")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
