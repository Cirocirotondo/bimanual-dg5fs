"""The Step rewind in the Training stage 2 basin_cube environment on the GPU (4 envs, one simulation per
process: tests/rewind_probe.py).

With the rewind off the environment must behave as before the rewind existed: the fixture
tests/fixtures/rewind_off_basin_cube1.npz was recorded with the code before it. The GPU physics is
not bit-reproducible from the first simulated step on (two runs of that code differ by up to 2e-3 in
the observations after a few steps and 1.6e-2 in the rewards after 40), so the observations at the
reset must match exactly, the rest within that noise, and the dones and Phases exactly.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the GPU")

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = Path(__file__).parent / "fixtures" / "rewind_off_basin_cube1.npz"


def _probe(mode, tmp_path, *settings):
    out = tmp_path / f"{mode}.npz"
    command = [sys.executable, str(Path(__file__).parent / "rewind_probe.py"), mode, str(out)]
    for setting in settings:
        command += ["--set", setting]
    completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=900)
    assert completed.returncode == 0, completed.stdout[-3000:] + completed.stderr[-3000:]
    return np.load(out)


def test_rewind_off_matches_the_rollout_recorded_before_it(tmp_path):
    recorded, now = np.load(FIXTURE), _probe("rollout", tmp_path)
    assert now["obs"].shape == recorded["obs"].shape                         # (41, 4, 241)
    np.testing.assert_array_equal(now["obs"][0], recorded["obs"][0])
    np.testing.assert_allclose(now["obs"][1], recorded["obs"][1], atol=1e-2)
    np.testing.assert_allclose(now["reward"][:10], recorded["reward"][:10], atol=3e-3)
    np.testing.assert_allclose(now["reward"], recorded["reward"], atol=5e-2)
    for key in ("terminated", "truncated", "reference_index"):
        np.testing.assert_array_equal(now[key], recorded[key])


def test_a_failure_start_teleports_the_cube_and_enters_the_setdown(tmp_path):
    from bimanual_dg5fs import scene
    from bimanual_training.motion_imitation_cfg import BimanualObjectImitationEnvCfg

    cfg = BimanualObjectImitationEnvCfg()
    seen = _probe("failure_start", tmp_path)
    assert seen["obs"].shape[-1] == 242
    # Started at a lifted frame (the basin's lift-off + 20 to its peak) with the cube lying on the Table
    # beside the basin, clear of it.
    start = seen["start_index"][0]
    assert ((start >= 1965) & (start <= 2194)).all()
    cube = seen["start_cube_pose"][0]
    np.testing.assert_allclose(cube[:, 2], scene.TABLE_TOP_Z + scene.OBJECT_SIZE / 2, atol=2e-3)
    assert (np.abs(cube[:, :2] - [0.0, -0.265]) <= cfg.rewind_cube_box_m).all()
    # At rest for rewind_rest_steps steps: the Set-down in every env, its bit observed, the Phase frozen.
    steps = cfg.rewind_rest_steps
    assert not seen["setdown"][:steps - 1].any() and seen["setdown"][steps - 1:].all()
    assert (seen["obs"][steps:, :, -1] == 1.0).all() and (seen["obs"][:steps, :, -1] == 0.0).all()
    index = seen["reference_index"]
    assert (index[steps - 1:] == index[steps - 1]).all()
    np.testing.assert_array_equal(index[steps - 1], start + steps)
    assert seen["allowed"].all() and not seen["terminated"].any()
    # The Phase keeps the full Demonstration's mapping (the sidecar's phase_last_index_of_source, 2606).
    from bimanual_training.motion_imitation_cfg import OBSERVATIONS_PER_LIMB

    np.testing.assert_allclose(seen["obs"][1:, :, 2 * OBSERVATIONS_PER_LIMB], index / 2606, atol=1e-6)
    # The cube stays on the Table.
    np.testing.assert_allclose(seen["cube_pose"][..., 2], scene.TABLE_TOP_Z + scene.OBJECT_SIZE / 2, atol=5e-3)


def test_the_setdown_reward_settings_change_the_reward_in_a_setdown_only(tmp_path):
    from bimanual_training.motion_imitation_cfg import BimanualObjectImitationEnvCfg

    steps = BimanualObjectImitationEnvCfg().rewind_rest_steps
    (tmp_path / "nominal").mkdir()
    (tmp_path / "wide").mkdir()
    nominal = _probe("failure_start", tmp_path / "nominal")
    wide = _probe("failure_start", tmp_path / "wide", "rewind_setdown_palm_std_m=0.2", "rewind_setdown_object_std_m=0.15",
                  "rewind_setdown_object_orientation_std_rad=1.0", "rewind_setdown_progress_weight=1.0")
    np.testing.assert_array_equal(wide["setdown"], nominal["setdown"])
    # Before the Set-down (the cube coming to rest) the same reward, within the GPU's noise; in it, the
    # wider Gaussians and the progress term add to it.
    np.testing.assert_allclose(wide["reward"][:steps - 1], nominal["reward"][:steps - 1], atol=3e-3)
    assert (wide["reward"][steps - 1:] - nominal["reward"][steps - 1:]).mean() > 0.3
