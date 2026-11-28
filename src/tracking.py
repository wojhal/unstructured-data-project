"""MLflow tracking for the topic-discovery project (T5).

Every run is logged to a LOCAL MLflow database (mlruns/mlruns.db, not committed)
AND written automatically to one small JSON file in reports/experiments/ (committed).
The JSON files are the shared record of the team; `sync_to_mlflow()` imports
everybody's JSON files into your local MLflow database so that `mlflow ui` shows all runs.

Usage (from a notebook or script):
    from src.tracking import start_run

    with start_run(
        method="lda_tfidf",                     # short name of the model family
        approach="baseline",                    # "baseline" | "A" | "B"
        params={"k": 20, "max_features": 8000},
        split="split_v1",
    ) as run:
        ...                                     # fit and evaluate
        run.log_metrics({"val_npmi": 0.12, "test_npmi": 0.11, "noise_share": 0.0})
        run.log_artifact("reports/figures/topics.png")

Browse runs (from the project root):
    mlflow ui --backend-store-uri sqlite:///mlruns/mlruns.db
then open http://localhost:5000

Import the runs of your teammates after `git pull`:
    python -m src.tracking sync
"""
import getpass
import json
import math
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import mlflow
from mlflow.entities import Metric, Param
from mlflow.tracking import MlflowClient

# -- Configuration -------------------------------------------------------------

EXPERIMENT_NAME = "topic-discovery"
DB_NAME = "mlruns.db"
SEED = 42


# -- Paths and setup -----------------------------------------------------------

def project_root() -> Path:
    """Repository root: the nearest parent of the working directory with .git
    (works from the project root, from notebooks/, and on Colab)."""
    cwd = Path.cwd().resolve()
    for p in [cwd, *cwd.parents]:
        if (p / ".git").exists() or (p / "requirements.txt").exists():
            return p
    return cwd


def experiments_dir() -> Path:
    d = project_root() / "reports" / "experiments"
    d.mkdir(parents=True, exist_ok=True)
    return d


def setup_mlflow(experiment_name: str = EXPERIMENT_NAME, db_name: str = DB_NAME) -> str:
    """Point MLflow to mlruns/mlruns.db in the project root and make sure the
    experiment exists with its artifacts in the project-level mlruns folder."""
    db_dir = project_root() / "mlruns"
    db_dir.mkdir(exist_ok=True)
    tracking_uri = f"sqlite:///{(db_dir / db_name).as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    if mlflow.get_experiment_by_name(experiment_name) is None:
        mlflow.create_experiment(experiment_name, artifact_location=db_dir.as_uri())
        print(f"Created MLflow experiment '{experiment_name}' in {db_dir}")
    mlflow.set_experiment(experiment_name)
    return tracking_uri


# -- Helpers ---------------------------------------------------------------------

def _git_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "unknown"


def _num(v):
    """Float for MLflow; None for NaN/inf so the JSON stays valid."""
    if v is None:
        return None
    v = float(v)
    return v if math.isfinite(v) else None


def _jsonable(x):
    return json.loads(json.dumps(x, default=str))


# -- Run -------------------------------------------------------------------------

class Run:
    """One experiment run. Use through `with start_run(...) as run:`."""

    def __init__(self, method, approach, params, split, run_name, tags):
        setup_mlflow()
        exp = mlflow.get_experiment_by_name(EXPERIMENT_NAME)

        self.method = method
        self.approach = approach
        self.user = getpass.getuser()
        self.started = datetime.now(timezone.utc)
        self.run_uid = (
            f"{self.user}-{self.started.strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:4]}"
        )

        # Iteration-based run name, like "lda_tfidf_run_3" (counted in your local DB)
        if run_name is None:
            existing = mlflow.search_runs(
                experiment_ids=[exp.experiment_id],
                filter_string=f"tags.method = '{method}'",
            )
            n = 1 if existing is None or existing.empty else len(existing) + 1
            run_name = f"{method}_run_{n}"
        self.run_name = run_name

        self.params = dict(params)
        self.params["seed"] = SEED
        self.params["split"] = split
        self.split = split
        self.tags = {
            "method": method,
            "approach": approach,
            "split": split,
            "user": self.user,
            "git_hash": _git_hash(),
            "run_uid": self.run_uid,
            "custom_run_id": run_name,
            **(tags or {}),
        }
        self.metrics = {}
        self.artifacts = []
        self._done = False

        self._run = mlflow.start_run(run_name=run_name)
        mlflow.set_tags(self.tags)
        mlflow.log_params({k: str(v)[:500] for k, v in self.params.items()})

    def log_metrics(self, metrics: dict, step=None):
        clean = {k: _num(v) for k, v in metrics.items()}
        mlflow.log_metrics({k: v for k, v in clean.items() if v is not None}, step=step)
        self.metrics.update(clean)  # JSON keeps the last value of each metric

    def log_artifact(self, path):
        """Attach a small file (figure, topic table, ...) to the run in your local MLflow."""
        mlflow.log_artifact(str(path))
        self.artifacts.append(Path(path).name)

    def finish(self, status: str = "FINISHED"):
        if self._done:
            return
        self._done = True
        mlflow.end_run(status=status)
        record = {
            "run_uid": self.run_uid,
            "run_name": self.run_name,
            "method": self.method,
            "approach": self.approach,
            "user": self.user,
            "started_at": self.started.isoformat(),
            "git_hash": self.tags["git_hash"],
            "seed": SEED,
            "split": self.split,
            "status": status,
            "params": _jsonable(self.params),
            "metrics": self.metrics,
            "tags": self.tags,
            "artifacts": self.artifacts,
        }
        fname = f"{self.method}__{self.user}__{self.started.strftime('%Y%m%dT%H%M%S')}.json"
        path = experiments_dir() / fname
        path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"MLflow run logged: {self.run_name} | JSON: {path.relative_to(project_root())}")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.finish("FAILED" if exc_type else "FINISHED")
        return False


def start_run(method, params, approach="baseline", split="split_v1", run_name=None, tags=None) -> Run:
    """Start a tracked run. Always use as a context manager."""
    return Run(method, approach, params, split, run_name, tags)


# -- Import teammates' runs into the local MLflow DB ----------------------------

def sync_to_mlflow() -> int:
    """Import every reports/experiments/*.json that is not yet in your local
    MLflow database, so `mlflow ui` shows the runs of the whole team.
    Returns the number of imported runs."""
    setup_mlflow()
    client = MlflowClient()
    exp = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    imported = 0
    for f in sorted(experiments_dir().glob("*.json")):
        rec = json.loads(f.read_text(encoding="utf-8"))
        uid = rec["run_uid"]
        found = client.search_runs([exp.experiment_id], filter_string=f"tags.run_uid = '{uid}'")
        if found:
            continue
        start_ms = int(datetime.fromisoformat(rec["started_at"]).timestamp() * 1000)
        tags = {k: str(v) for k, v in rec.get("tags", {}).items()}
        tags["mlflow.runName"] = rec["run_name"]
        tags["imported_from"] = f.name
        run = client.create_run(exp.experiment_id, start_time=start_ms, tags=tags)
        client.log_batch(
            run.info.run_id,
            params=[Param(k, str(v)[:500]) for k, v in rec.get("params", {}).items()],
            metrics=[
                Metric(k, float(v), start_ms, 0)
                for k, v in rec.get("metrics", {}).items()
                if v is not None
            ],
        )
        client.set_terminated(run.info.run_id, status=rec.get("status", "FINISHED"), end_time=start_ms)
        imported += 1
    print(f"Imported {imported} new run(s) into {mlflow.get_tracking_uri()}")
    return imported


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "sync":
        sync_to_mlflow()
    else:
        print("Usage: python -m src.tracking sync")
        print("UI:    mlflow ui --backend-store-uri sqlite:///mlruns/mlruns.db")
