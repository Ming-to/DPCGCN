from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


class Logger:
    def __init__(self, runs: int) -> None:
        self.records: list[dict[str, object] | None] = [None for _ in range(runs)]

    def add_result(
        self,
        run: int,
        best_epoch: int,
        validation: float,
        test: float,
        runtime_seconds: float,
        diagnostics: dict[str, list[float]],
    ) -> None:
        self.records[run] = {
            "run": run,
            "best_epoch": best_epoch,
            "validation": validation,
            "test": test,
            "runtime_seconds": runtime_seconds,
            "diagnostics": diagnostics,
        }

    def print_statistics(self, run: int | None = None) -> np.ndarray:
        if run is not None:
            record = self.records[run]
            if record is None:
                raise RuntimeError(f"run {run} has no result")
            print(
                f"Run {run + 1:02d}: best_epoch={record['best_epoch']} "
                f"valid={100.0 * float(record['validation']):.2f} "
                f"test={100.0 * float(record['test']):.2f}",
                flush=True,
            )
            return np.asarray([100.0 * float(record["test"])])
        if any(record is None for record in self.records):
            raise RuntimeError("not all runs have results")
        tests = np.asarray(
            [100.0 * float(record["test"]) for record in self.records if record]
        )
        print(
            f"All runs: Final Test {tests.mean():.6f} +/- {tests.std():.6f}",
            flush=True,
        )
        return tests

    def save(
        self,
        output_dir: Path,
        configuration: dict[str, object],
    ) -> None:
        if any(record is None for record in self.records):
            raise RuntimeError("not all runs have results")
        records = [record for record in self.records if record]
        tests = np.asarray([100.0 * float(record["test"]) for record in records])
        output_dir.mkdir(parents=True, exist_ok=True)
        summary = {
            "configuration": configuration,
            "test_scores": tests.tolist(),
            "test_mean": float(tests.mean()),
            "test_population_std": float(tests.std()),
            "best_epochs": [int(record["best_epoch"]) for record in records],
        }
        (output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n",
            encoding="utf-8",
        )
        with (output_dir / "runs.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=(
                    "run",
                    "best_epoch",
                    "validation",
                    "test",
                    "runtime_seconds",
                    "diagnostics",
                ),
            )
            writer.writeheader()
            for record in records:
                writer.writerow(
                    {**record, "diagnostics": json.dumps(record["diagnostics"])}
                )
