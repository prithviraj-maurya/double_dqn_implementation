"""Mix-ups that cost a whole training run if nobody notices them."""

from dataclasses import replace

import torch

from dqn.train import PRESETS, train


def test_only_the_double_preset_uses_double_dqn():
    assert not PRESETS["pong"].double and PRESETS["pong_double"].double
    assert replace(PRESETS["pong"], double=True) == PRESETS["pong_double"]


def test_checkpoints_are_kept_and_labelled(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    train(replace(PRESETS["catch"], total_steps=250, learning_starts=50, save_every=100, seed=7), "cpu")
    (run,) = (tmp_path / "checkpoints").iterdir()
    assert run.name.startswith("Catch_standard_seed7_")
    names = sorted(p.name for p in run.iterdir())
    assert names == ["latest.pt"] + [f"step_{s:08d}.pt" for s in (0, 100, 200, 249)]
    assert torch.load(run / "latest.pt")["step"] == 249
