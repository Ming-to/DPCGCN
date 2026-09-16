from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


class Logger:
    def __init__(self, runs: int) -> None:
        self.results: list[list[dict[str, float | int]]] = [
            [] for _ in range(runs)
        ]
        self.diagnostics: list[dict[str, list[float]] | None] = [
            None for _ in range(runs)
        ]

    def add_result(
        self,
        run: int,
        epoch: int,
        loss: float,
        scores: tuple[float, float, float],
    ) -> None:
        self.results[run].append(
            {
                "epoch": epoch,
                "loss": loss,
                "train": scores[0],
                "valid": scores[1],
                "test": scores[2],
            }
        )

    def best_result(self, run: int) -> dict[str, float | int]:
        if not self.results[run]:
            raise RuntimeError(f"run {run} has no evaluation result")
        return max(self.results[run], key=lambda record: float(record["valid"]))

    def finish_run(self, run: int, diagnostics: dict[str, list[float]]) -> None:
        self.diagnostics[run] = diagnostics

    def print_statistics(self, run: int | None = None) -> np.ndarray:
        if run is not None:
            record = self.best_result(run)
            print(
                f"Run {run + 1:02d}: best_epoch={record['epoch']} "
                f"valid={100.0 * float(record['valid']):.2f} "
                f"test={100.0 * float(record['test']):.2f}",
                flush=True,
            )
            return np.asarray([100.0 * float(record["test"])])
        selected = [self.best_result(index) for index in range(len(self.results))]
        tests = np.asarray([100.0 * float(record["test"]) for record in selected])
        print(
            f"All runs: Final Test {tests.mean():.6f} +/- "
            f"{tests.std():.6f}",
            flush=True,
        )
        return tests

    def save(
        self,
        output_dir: Path,
        configuration: dict[str, object],
        metric: str,
    ) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        selected = [self.best_result(index) for index in range(len(self.results))]
        tests = np.asarray([100.0 * float(record["test"]) for record in selected])
        summary = {
            "configuration": configuration,
            "metric": metric,
            "test_scores": tests.tolist(),
            "test_mean": float(tests.mean()),
            "test_population_std": float(tests.std()),
            "best_epochs": [int(record["epoch"]) for record in selected],
        }
        (output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n",
            encoding="utf-8",
        )
        with (output_dir / "runs.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=("run", "best_epoch", "validation", "test", "diagnostics"),
            )
            writer.writeheader()
            for run, record in enumerate(selected):
                writer.writerow(
                    {
                        "run": run,
                        "best_epoch": record["epoch"],
                        "validation": record["valid"],
                        "test": record["test"],
                        "diagnostics": json.dumps(self.diagnostics[run]),
                    }
                )
