"""CLI entry point for executing Phase 4 ablations, cost curves, and HAC/DM analysis."""

from __future__ import annotations

import argparse

from src.analysis import run_phase4_analysis
from src.sweeps import run_phase4_sweeps


def main() -> None:
    parser = argparse.ArgumentParser(description="Run financial-statsformer benchmarks.")
    parser.add_argument("--config", default="configs/experiment.yaml", help="Path to experiment YAML.")
    parser.add_argument("--phase", type=int, default=4, choices=[4], help="Benchmark phase to run.")
    parser.add_argument("--quick", action="store_true", help="Fast smoke test (2 shuffle seeds, 400 bootstrap draws).")
    parser.add_argument("--skip-window-sweep", action="store_true", help="Skip the 63/126/252/504 rolling-window sweep.")
    parser.add_argument("--analysis-only", action="store_true", help="Re-run src/analysis.py on saved Phase 4 artifacts.")
    args = parser.parse_args()

    if not args.analysis_only:
        run_phase4_sweeps(
            config_path=args.config,
            quick=args.quick,
            skip_window_sweep=args.skip_window_sweep,
        )
    run_phase4_analysis(config_path=args.config, quick=args.quick)


if __name__ == "__main__":
    main()