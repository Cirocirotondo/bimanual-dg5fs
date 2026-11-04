"""The training stack's bags (training/bimanual_training/bag.py): each is the Scene's bag of the same
name, with its end lift, and its Grip points are the tips of its rounded ends or its seams."""
import mujoco
import numpy as np
import pytest

from bimanual_dg5fs import scene
from bimanual_training import bag
from bimanual_training.object_imitation_env import BAGS, TRAINED_OBJECTS


def test_every_scene_bag_is_trained():
    assert bag.BAGS == BAGS == scene.BAGS
    assert set(scene.BAGS) <= set(TRAINED_OBJECTS)


@pytest.mark.parametrize("name", scene.BAGS)
def test_bag_model_is_the_scene_bag(name):
    model, in_scene = bag.bag_model(name), scene.build_model(name)
    names = [model.geom(g).name for g in range(model.ngeom)]
    assert names == [n for n in (in_scene.geom(g).name for g in range(in_scene.ngeom)) if n.startswith("bag_")]
    for i in (0, scene.BAG_SEGMENTS - 1):
        ramped = scene.bag_end_lift(name) > 0.0
        assert model.geom(f"bag_{i}").type == (mujoco.mjtGeom.mjGEOM_MESH if ramped else mujoco.mjtGeom.mjGEOM_BOX)
    assert model.body_mass[1:].sum() == pytest.approx(scene.BAG_MASS)


def test_original_bag_grips_at_the_tips_of_its_rounded_ends():
    model = bag.bag_model("bag_original")
    points = bag.end_points("bag_original")
    assert [body for body, _ in points] == [f"bag_segment_{scene.BAG_SEGMENTS - 1}", "bag_segment_0"]
    for (body, point), side in zip(points, ("left", "right")):
        geom = model.geom(f"bag_end_{side}").id
        start, count = model.mesh_vertadr[model.geom_dataid[geom]], model.mesh_vertnum[model.geom_dataid[geom]]
        rotation = np.zeros(9)
        mujoco.mju_quat2Mat(rotation, model.geom_quat[geom])
        # The mesh's vertices in the end segment's body frame: its outermost ones are the tip.
        vertices = model.mesh_vert[start:start + count] @ rotation.reshape(3, 3).T + model.geom_pos[geom]
        outer = vertices[np.abs(vertices[:, 0]) >= np.abs(vertices[:, 0]).max() - 1e-6]
        assert point.numpy() == pytest.approx(np.array([outer[0, 0], 0.0, outer[:, 2].mean()]), abs=1e-6)
    # The same points as the plain bag's: a policy of one observes the other's Grip points alike.
    for (_, a), (_, b) in zip(points, bag.end_points("bag")):
        assert a.numpy() == pytest.approx(b.numpy())
