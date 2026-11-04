"""The Student observation groups and the Task evaluation episode in the Training stage 2 basin
environment with grasp recovery, on the GPU (4 envs, one simulation per process: tests/student_probe.py).

With student_observations off the environment returns the "policy" group alone, as before (the
recovery-off rollout is pinned by tests/test_recovery_env.py's fixture); on, "policy" is unchanged
(exactly at the reset, within the GPU's run-to-run noise after it, the dones and Phases exactly) and
"student" / "privileged" are its masked columns. The GPU physics is not bit-reproducible from the first
simulated step on, hence the tolerances (tests/test_recovery_env.py)."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the GPU")

ROOT = Path(__file__).resolve().parents[1]


def _probe(mode, tmp_path, *settings):
    out = tmp_path / f"{mode}_{len(settings)}.npz"
    command = [sys.executable, str(Path(__file__).parent / "student_probe.py"), mode, str(out)]
    for setting in settings:
        command += ["--set", setting]
    completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=900)
    assert completed.returncode == 0, completed.stdout[-3000:] + completed.stderr[-3000:]
    return np.load(out)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("student")
    return _probe("rollout", tmp_path), _probe("rollout", tmp_path, "student_observations=true")


def test_student_group_is_the_masked_policy_observation(runs):
    from bimanual_training.motion_imitation_cfg import student_observation_layout

    _, on = runs
    assert list(on["groups"]) == ["policy", "privileged", "student"]
    assert list(on["spaces"]) == [233, 5, 228]
    kept, privileged, _ = student_observation_layout("basin", recovery_enabled=True)
    policy = on["policy"]                                                  # (41, 4, 233)
    np.testing.assert_array_equal(on["student"], policy[..., kept])
    np.testing.assert_array_equal(on["privileged"], policy[..., privileged])
    # The shared Phase: the Reference frame over basin_3's last index.
    phase = on["privileged"][1:, :, 0] * 1233.0
    np.testing.assert_allclose(phase, on["reference_index"], atol=1e-3)
    assert set(np.unique(on["privileged"][..., 1:3])) <= {0.0, 1.0}


def test_flag_changes_nothing_else(runs):
    off, on = runs
    assert list(off["groups"]) == ["policy"] and list(off["spaces"]) == [233]
    np.testing.assert_array_equal(off["policy"][0], on["policy"][0])
    np.testing.assert_allclose(off["policy"][1], on["policy"][1], atol=1e-4)
    np.testing.assert_allclose(off["reward"], on["reward"], atol=1e-2)
    for key in ("terminated", "truncated", "reference_index"):
        np.testing.assert_array_equal(off[key], on[key])


def test_task_episode_ignores_tracking_and_times_out_on_its_budget(tmp_path):
    seen = _probe("task", tmp_path)
    terminated, truncated = seen["terminated"], seen["truncated"]          # (40, 4)
    assert not terminated.any()
    # Budget 30 steps: the 30th step times every env out (then they restart).
    np.testing.assert_array_equal(truncated[29], np.ones(4, bool))
    assert not truncated[:29].any()
