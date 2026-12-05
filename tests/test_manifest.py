import json

import numpy as np

import src.eval.metrics
import src.train
from experiments import runner


class _Model:
    def save(self, path):
        open(f"{path}.zip", "w").close()


def test_job_writes_manifest(tmp_path, monkeypatch):
    # pas d'entraînement réel : train / rollout / métriques remplacés par des stubs
    monkeypatch.setattr(runner, "CKPT", tmp_path)
    monkeypatch.setattr(runner, "load_ds", lambda *a: {"rf": np.zeros(3)})
    monkeypatch.setattr(src.train, "train_agent", lambda *a, **k: _Model())
    monkeypatch.setattr(src.train, "make_env", lambda *a, **k: None)
    monkeypatch.setattr(src.train, "run_agent", lambda *a: {"values": np.ones(3), "t": np.arange(3), "turnover": 0})
    monkeypatch.setattr(src.eval.metrics, "compute_metrics", lambda *a: {"Sharpe": np.float64(0.5)})
    cfg = {"timesteps": 1000, "env_kwargs": {"fee": 0.001}, "algo_kwargs": {"lr": lambda p: p}}
    runner._job("exp_t", "base", cfg, 3, ("val", "test"))

    m = json.loads((tmp_path / "exp_t" / "base_s3.json").read_text())
    assert {"git_sha", "git_dirty", "timestamp_utc", "hostname", "python", "versions", "data_sha256"} <= m.keys()
    assert (m["exp"], m["config_name"], m["seed"], m["timesteps"]) == ("exp_t", "base", 3, 1000)
    assert m["config"]["env_kwargs"] == {"fee": 0.001} and isinstance(m["config"]["algo_kwargs"]["lr"], str)
    assert m["metrics"]["test"]["Sharpe"] == 0.5
    assert {"torch", "stable-baselines3", "numpy"} <= m["versions"].keys()
    assert "market.csv.gz" in m["data_sha256"] and len(m["data_sha256"]["market.csv.gz"]) == 64


def test_bptt_final_job_writes_manifest(tmp_path, monkeypatch):
    # chemin hors runner (exp9, BPTT) : entraînement / évaluation remplacés par des stubs
    from experiments import exp9_bptt
    monkeypatch.setattr(exp9_bptt, "CKPT", tmp_path)
    monkeypatch.setattr(exp9_bptt, "load_ds", lambda *a: {"dates": None, "rf": np.zeros(3)})
    monkeypatch.setattr(exp9_bptt, "split_bounds", lambda *a: (0, 3))
    monkeypatch.setattr(exp9_bptt, "train_bptt", lambda *a, **k: (None, {"best_epoch": 7}))
    monkeypatch.setattr(exp9_bptt, "save_bptt", lambda pol, path: open(path, "w").close())
    monkeypatch.setattr(exp9_bptt, "evaluate_bptt", lambda *a, **k: {"values": np.ones(3), "t": np.arange(3), "turnover": 0})
    monkeypatch.setattr(exp9_bptt, "compute_metrics", lambda *a: {"Sharpe": np.float64(0.4)})
    monkeypatch.setattr(exp9_bptt, "load_best_config", lambda: ("best", {}))
    exp9_bptt._final_job({"lr": 1e-3}, 2, "cpu")

    assert (tmp_path / "exp9_bptt" / "bptt_s2.pt").exists()
    m = json.loads((tmp_path / "exp9_bptt" / "bptt_s2.json").read_text())
    assert (m["exp"], m["config_name"], m["seed"], m["config"], m["best_epoch"]) == ("exp9_bptt", "best", 2, {"lr": 1e-3}, 7)
    assert m["metrics"]["test"]["Sharpe"] == 0.4 and m["git_sha"] is not None
