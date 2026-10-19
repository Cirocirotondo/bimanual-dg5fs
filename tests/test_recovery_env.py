"""Grasp recovery in the Training stage 2 basin environment on the GPU (4 envs, one simulation per
process: tests/recovery_probe.py).

With recovery off the environment must behave as before grasp recovery existed: the fixture
tests/fixtures/recovery_off_basin3.npz was recorded with the code before it. The GPU physics is
not bit-reproducible from the first simulated step on (two runs of that code differ by ~1e-6 in
the observations after one step and up to 4e-3 in the rewards after 40), so the observations at
the reset must match exactly, the rest within that noise, and the dones and Phases exactly.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the GPU")

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = Path(__file__).parent / "fixtures" / "recovery_off_basin3.npz"


def _probe(mode, tmp_path, *settings):
    out = tmp_path / f"{mode}.npz"
    command = [sys.executable, str(Path(__file__).parent / "recovery_probe.py"), mode, str(out)]
    for setting in settings:
        command += ["--set", setting]
    completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=900)
    assert completed.returncode == 0, completed.stdout[-3000:] + completed.stderr[-3000:]
    return np.load(out)


def test_recovery_off_matches_the_rollout_recorded_before_it(tmp_path):
    recorded, now = np.load(FIXTURE), _probe("rollout", tmp_path)
    assert now["obs"].shape == recorded["obs_all"].shape                    # (41, 4, 223)
    np.testing.assert_array_equal(now["obs"][0], recorded["obs"][0])
    np.testing.assert_allclose(now["obs"][1], recorded["obs"][1], atol=1e-4)
    np.testing.assert_allclose(now["reward"], recorded["reward"], atol=1e-2)
    np.testing.assert_allclose(now["reward"][:10], recorded["reward"][:10], atol=2e-3)
    for key in ("terminated", "truncated", "reference_index"):
        np.testing.assert_array_equal(now[key], recorded[key])


def test_forced_release_opens_the_hand_and_ends_in_a_recovery(tmp_path):
    seen = _probe("forced_release", tmp_path)
    assert seen["obs"].shape[-1] == 233
    # From frame 700, released at frame 710: the left Hand's targets are its open pose for
    # recovery_release_steps steps from the next step on, the right Hand's never; then the Phase
    # freezes in a Recovery, so compare the release's own steps only.
    from bimanual_training.motion_imitation_cfg import BimanualObjectImitationEnvCfg

    release = BimanualObjectImitationEnvCfg().recovery_release_steps
    steps = 10 + release
    # The release's last step (frame 710 + release) declares the left Hand lost: a Recovery in every env.
    assert seen["lost"][steps - 1][:, 0].all() and not seen["lost"][steps - 1][:, 1].any()
    seen = {key: value[:steps] for key, value in seen.items() if key != "open_hand"} | {"open_hand": seen["open_hand"]}
    index = seen["reference_index"][:, 0]
    released = (index > 710) & (index <= 710 + release)
    left_open = np.all(np.isclose(seen["hand_targets"][:, :, 0], seen["open_hand"][0]), axis=-1)   # (T, N)
    right_open = np.all(np.isclose(seen["hand_targets"][:, :, 1], seen["open_hand"][1]), axis=-1)
    np.testing.assert_array_equal(left_open, np.repeat(released[:, None], 4, axis=1))
    assert not right_open.any()
    np.testing.assert_array_equal(seen["loss_allowed"], np.repeat((index >= 710)[:, None], 4, axis=1))
