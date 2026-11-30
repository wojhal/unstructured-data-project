"""Comparison table built from the shared run logs (reports/experiments/*.json).

Needs only pandas, not MLflow. The table lists ALL finished runs. The run with the best
SELECT_METRIC on the validation set, per (approach, method), is marked "best".
Choose by validation only, never by test score.

Usage:
    python -m src.compare                 # prints the table of all runs, writes CSV and LaTeX to reports/
or in a notebook:
    from src.compare import load_runs, all_runs_table, best_per_method
    table = all_runs_table(load_runs())   # all runs, "best" column marks the selected ones
    best = best_per_method(load_runs())   # only the selected run per method
"""
import json
from pathlib import Path

import pandas as pd

SELECT_METRIC = "val_npmi"          # chosen on validation
HIGHER_IS_BETTER = True
SHOW_METRICS = [
    "n_topics", "noise_share",
    "val_npmi", "test_npmi",
    "val_diversity", "test_diversity",
    "val_silhouette", "nmi_category",
    "runtime_s",
]


def _root() -> Path:
    cwd = Path.cwd().resolve()
    for p in [cwd, *cwd.parents]:
        if (p / ".git").exists() or (p / "requirements.txt").exists():
            return p
    return cwd


def load_runs(directory=None, only_finished: bool = True) -> pd.DataFrame:
    """One row per run: info columns, `param.<name>` and `metric.<name>` columns."""
    d = Path(directory) if directory else _root() / "reports" / "experiments"
    rows = []
    for f in sorted(d.glob("*.json")):
        rec = json.loads(f.read_text(encoding="utf-8"))
        row = {
            k: rec.get(k)
            for k in ("run_uid", "run_name", "method", "approach", "user",
                      "started_at", "git_hash", "split", "status")
        }
        row.update({f"param.{k}": v for k, v in rec.get("params", {}).items()})
        row.update({f"metric.{k}": v for k, v in rec.get("metrics", {}).items()})
        rows.append(row)
    df = pd.DataFrame(rows)
    if only_finished and not df.empty:
        df = df[df["status"] == "FINISHED"].reset_index(drop=True)
    return df

def selectable(d: pd.DataFrame, col: str) -> pd.DataFrame:
    """Runs that "best" may choose from. A method that has runs with test metrics
    (approach A's final run, the baselines) is limited to them, so tuning-only sweep
    rows are never marked best. A method without any test run keeps all its runs."""
    d = d.dropna(subset=[col])
    if "metric.test_npmi" not in d.columns:
        return d
    has_test = d["metric.test_npmi"].notna()
    any_test = has_test.groupby([d["approach"], d["method"]]).transform("any")
    return d[has_test | ~any_test]


def best_per_method(df: pd.DataFrame, select_metric: str = SELECT_METRIC,
                    higher_is_better: bool = HIGHER_IS_BETTER,
                    show=SHOW_METRICS) -> pd.DataFrame:
    """Best run per (approach, method), chosen on `select_metric`."""
    col = f"metric.{select_metric}"
    if df.empty or col not in df.columns:
        return pd.DataFrame()
    d = selectable(df, col)
    pick = d.groupby(["approach", "method"])[col]
    pick = d.groupby(["approach", "method"])[col]
    idx = pick.idxmax() if higher_is_better else pick.idxmin()
    best = d.loc[idx.values].sort_values(["approach", "method"])
    cols = ["approach", "method", "run_name", "user", "split"]
    cols += [f"metric.{m}" for m in show if f"metric.{m}" in best.columns]
    out = best[cols].rename(columns=lambda c: c.replace("metric.", ""))
    return out.reset_index(drop=True)


def all_runs_table(df: pd.DataFrame, select_metric: str = SELECT_METRIC,
                   higher_is_better: bool = HIGHER_IS_BETTER,
                   show=SHOW_METRICS) -> pd.DataFrame:
    """All runs, sorted by approach, method and the selection metric.
    Column `best` is "yes" for the validation-best run of each (approach, method)."""
    col = f"metric.{select_metric}"
    if df.empty or col not in df.columns:
        return pd.DataFrame()
    d = df.copy().reset_index(drop=True)
    pick = selectable(d, col).groupby(["approach", "method"])[col]
    idx = pick.idxmax() if higher_is_better else pick.idxmin()
    d["best"] = d.index.isin(idx.values)
    d["best"] = d["best"].map({True: "yes", False: ""})
    skip = {"param.seed", "param.split"}
    pcols = [c for c in d.columns if c.startswith("param.") and c not in skip]
    d["params"] = d[pcols].apply(
        lambda r: ", ".join(f"{c[6:]}={v}" for c, v in r.items() if pd.notna(v)), axis=1)
    d = d.sort_values(["approach", "method", col], ascending=[True, True, not higher_is_better])
    cols = ["approach", "method", "run_name", "user", "params", "best"]
    cols += [f"metric.{m}" for m in show if f"metric.{m}" in d.columns]
    return d[cols].rename(columns=lambda c: c.replace("metric.", "")).reset_index(drop=True)


def main():
    df = load_runs()
    if df.empty:
        print("No finished runs found in reports/experiments/.")
        return
    table = all_runs_table(df)
    if table.empty:
        print(f"No run has the metric '{SELECT_METRIC}' yet.")
        return
    print(f"{len(df)} finished runs. best = highest {SELECT_METRIC} per method (chosen on validation).\n")
    print(table.to_string(index=False))
    out = _root() / "reports"
    out.mkdir(exist_ok=True)
    table.to_csv(out / "comparison_table.csv", index=False)
    best = best_per_method(df)
    (out / "comparison_table.tex").write_text(
        best.to_latex(index=False, float_format="%.3f",
                      caption="Best run per method, selected on validation NPMI.",
                      label="tab:comparison"),
        encoding="utf-8",
    )
    print("\nWritten: reports/comparison_table.csv (all runs) and reports/comparison_table.tex (best per method)")


if __name__ == "__main__":
    main()
