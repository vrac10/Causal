"""ResultsLogger — log, save, and visualize evaluation results.

Outputs:
  - JSON file with all metrics
  - CSV summary table (pandas DataFrame)
  - Bar chart: OOD AUC comparison across all configs
  - Delta AUC heatmap
  - wandb run (if WANDB_API_KEY set)
  - Rich console table
"""
import matplotlib

matplotlib.use("Agg")

import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from rich.console import Console
from rich.table import Table

from .evaluator import ResultsTable
from .metrics import compute_delta_table
from circuit_pruning.utils import get_logger, save_json

logger = get_logger(__name__)
console = Console()

CONFIG_ORDER = ["baseline", "full_surgical", "top3_only", "layer_level", "random_control"]
CONFIG_DISPLAY = {
    "baseline": "Unpruned Baseline",
    "full_surgical": "Full Surgical Pruning",
    "top3_only": "Top-3 Heads Only",
    "layer_level": "Layer-Level Ablation",
    "random_control": "Random Control (negative) ///",
}


class ResultsLogger:
    """Persist, visualize, and optionally log results to wandb."""

    def __init__(self, output_dir: Union[str, Path] = "/outputs") -> None:
        self.output_dir = Path(output_dir)
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # ------------------------------------------------------------------
    # Weights & Biases logging
    # ------------------------------------------------------------------

    def log_to_wandb(self, results: ResultsTable, run_name: Optional[str] = None) -> None:
        api_key = os.environ.get("WANDB_API_KEY", "")
        if not api_key:
            logger.info("WANDB_API_KEY not set — skipping wandb logging.")
            return

        try:
            import wandb  # type: ignore

            wandb.init(
                project=os.environ.get("WANDB_PROJECT", "circuit-guided-pruning"),
                name=run_name or f"eval_{self.timestamp}",
                reinit=True,
            )
            for config_name, ds_results in results.results.items():
                for dataset, metrics in ds_results.items():
                    wandb.log(
                        {
                            f"{config_name}/{dataset}/auc_roc": metrics.auc_roc,
                            f"{config_name}/{dataset}/eer": metrics.eer,
                            f"{config_name}/{dataset}/average_precision": metrics.average_precision,
                        }
                    )
            wandb.finish()
            logger.info("Results logged to wandb.")
        except Exception as exc:
            logger.warning(f"wandb logging failed: {exc}")

    # ------------------------------------------------------------------
    # JSON + CSV persistence
    # ------------------------------------------------------------------

    def save_results(self, results: ResultsTable, subdir: str = "eval_results") -> Path:
        out_dir = self.output_dir / subdir
        out_dir.mkdir(parents=True, exist_ok=True)
        json_path = out_dir / f"results_{self.timestamp}.json"
        save_json(results.summary_dict(), json_path)
        logger.info(f"Results JSON saved to {json_path}")
        return json_path

    def generate_summary_table(self, results: ResultsTable) -> pd.DataFrame:
        """Build a tidy DataFrame with one row per (config, dataset)."""
        rows = []
        datasets = sorted(
            {ds for ds_results in results.results.values() for ds in ds_results}
        )
        ood_datasets = [d for d in datasets if d != "ffpp"]

        for config_name in CONFIG_ORDER:
            if config_name not in results.results:
                continue
            ds_results = results.results[config_name]
            row: Dict = {"config": CONFIG_DISPLAY.get(config_name, config_name)}
            ood_aucs = []
            for ds in datasets:
                m = ds_results.get(ds)
                if m:
                    row[f"{ds.upper()} AUC"] = round(m.auc_roc, 4)
                    row[f"{ds.upper()} CI"] = f"[{m.auc_ci_low:.3f}, {m.auc_ci_high:.3f}]"
                    if ds in ood_datasets:
                        ood_aucs.append(m.auc_roc)
            if ood_aucs:
                row["Avg OOD AUC"] = round(np.mean(ood_aucs), 4)
            row["is_control"] = config_name == "random_control"
            rows.append(row)

        df = pd.DataFrame(rows)
        out_dir = self.output_dir / "eval_results"
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_path = out_dir / "results_table.csv"
        df.to_csv(csv_path, index=False)
        logger.info(f"Results CSV saved to {csv_path}")
        return df

    # ------------------------------------------------------------------
    # Visualizations
    # ------------------------------------------------------------------

    def plot_auc_comparison(
        self,
        results: ResultsTable,
        save_path: Optional[Union[str, Path]] = None,
    ) -> plt.Figure:
        """Side-by-side bar chart for OOD datasets across all configs."""
        datasets = sorted(
            {ds for ds_r in results.results.values() for ds in ds_r if ds != "ffpp"}
        )
        configs = [c for c in CONFIG_ORDER if c in results.results]
        x = np.arange(len(datasets))
        width = 0.7 / len(configs)
        colors = plt.cm.tab10(np.linspace(0, 0.8, len(configs)))

        fig, ax = plt.subplots(figsize=(12, 6))
        for i, (cfg, color) in enumerate(zip(configs, colors)):
            aucs = [results.get_auc(cfg, ds) for ds in datasets]
            offset = (i - len(configs) / 2 + 0.5) * width
            bars = ax.bar(
                x + offset, aucs, width,
                label=CONFIG_DISPLAY.get(cfg, cfg),
                color=color, alpha=0.85,
            )
            if cfg == "random_control":
                for bar in bars:
                    bar.set_hatch("///")
                    bar.set_edgecolor("black")

        ax.set_xticks(x)
        ax.set_xticklabels([d.upper() for d in datasets], fontsize=12)
        ax.set_ylabel("AUC-ROC", fontsize=12)
        ax.set_title("OOD AUC Comparison — Surgical Pruning vs Baselines", fontsize=14, fontweight="bold")
        ax.set_ylim(0.5, 1.0)
        ax.legend(loc="lower right", fontsize=8, ncol=2)
        ax.grid(True, axis="y", alpha=0.3)

        if save_path is None:
            save_path = self.output_dir / "figures" / "auc_comparison_bar.png"
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"AUC comparison chart saved to {save_path}")
        return fig

    def plot_delta_auc_heatmap(
        self,
        results: ResultsTable,
        save_path: Optional[Union[str, Path]] = None,
    ) -> plt.Figure:
        """Heatmap of AUC delta vs baseline per (config, dataset)."""
        configs = [c for c in CONFIG_ORDER[1:] if c in results.results]
        datasets = sorted(
            {ds for ds_r in results.results.values() for ds in ds_r}
        )
        baseline_aucs = {
            ds: results.get_auc("baseline", ds) for ds in datasets
        }

        matrix = np.zeros((len(configs), len(datasets)))
        for i, cfg in enumerate(configs):
            for j, ds in enumerate(datasets):
                delta = results.get_auc(cfg, ds) - baseline_aucs.get(ds, 0.0)
                matrix[i, j] = delta

        fig, ax = plt.subplots(figsize=(10, 5))
        sns.heatmap(
            matrix,
            ax=ax,
            annot=True,
            fmt=".3f",
            cmap="RdYlGn",
            center=0,
            xticklabels=[d.upper() for d in datasets],
            yticklabels=[CONFIG_DISPLAY.get(c, c) for c in configs],
            cbar_kws={"label": "ΔAUC vs Baseline"},
        )
        ax.set_title("Delta AUC vs Unpruned Baseline", fontsize=13, fontweight="bold")
        ax.set_xlabel("Dataset")

        if save_path is None:
            save_path = self.output_dir / "figures" / "delta_auc_heatmap.png"
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"Delta AUC heatmap saved to {save_path}")
        return fig

    # ------------------------------------------------------------------
    # Rich console summary
    # ------------------------------------------------------------------

    def print_summary(self, results: ResultsTable) -> None:
        datasets = sorted(
            {ds for ds_r in results.results.values() for ds in ds_r}
        )
        table = Table(title="Evaluation Results", show_header=True, header_style="bold cyan")
        table.add_column("Config", style="bold")
        for ds in datasets:
            table.add_column(f"{ds.upper()} AUC", justify="right")
        table.add_column("Avg OOD AUC", justify="right", style="green")

        ood_datasets = [d for d in datasets if d != "ffpp"]
        for config_name in CONFIG_ORDER:
            if config_name not in results.results:
                continue
            display = CONFIG_DISPLAY.get(config_name, config_name)
            row = [display]
            ood_aucs = []
            for ds in datasets:
                m = results.results[config_name].get(ds)
                val = f"{m.auc_roc:.4f}" if m else "—"
                row.append(val)
                if ds in ood_datasets and m:
                    ood_aucs.append(m.auc_roc)
            row.append(f"{np.mean(ood_aucs):.4f}" if ood_aucs else "—")
            style = "yellow" if config_name == "random_control" else None
            table.add_row(*row, style=style)

        console.print(table)

    # ------------------------------------------------------------------
    # Full run
    # ------------------------------------------------------------------

    def log_all(self, results: ResultsTable, run_name: Optional[str] = None) -> None:
        """Run all logging/saving steps in order."""
        self.save_results(results)
        df = self.generate_summary_table(results)
        self.plot_auc_comparison(results)
        self.plot_delta_auc_heatmap(results)
        self.print_summary(results)
        self.log_to_wandb(results, run_name=run_name)
