"""Outputs: where per-Limb joint targets go (docs/adr/0002).

An output takes ``{side: core.LimbTargets}`` every control tick and reports
what the robot actually did. Only the simulation exists today; a real-robot
output (Hand targets to Tesollo's ROS 2 driver, Arm targets to the UR
impedance controller) implements the same three methods.
"""
import mujoco
import numpy as np

from bimanual_dg5fs import scene


class SimOutput:
    """Drives the Scene's position actuators and steps the physics."""

    def __init__(self, model, data, control_dt):
        self.model = model
        self.data = data
        self.substeps = max(1, int(round(control_dt / model.opt.timestep)))
        self.actuator = {s: {"arm": [model.actuator(f"{s}/{j}").id for j in scene.ARM_JOINTS],
                             "hand": [model.actuator(f"{s}/{j}").id for j in scene.HAND_JOINTS]}
                         for s in scene.SIDES}
        self.qadr = {s: {"arm": [model.joint(f"{s}/{j}").qposadr[0] for j in scene.ARM_JOINTS],
                         "hand": [model.joint(f"{s}/{j}").qposadr[0] for j in scene.HAND_JOINTS]}
                     for s in scene.SIDES}
        # A soft Object (scene.FLEX_OBJECTS) has no free joint: its state is its vertices.
        self.flex = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, "bag_flex") >= 0
        self.object_qadr = None if self.flex else model.joint("object_free").qposadr[0]
        # An articulated Object's joints (scene.OBJECT_JOINTS), e.g. the book's cover hinge.
        self.object_joint_qadr = [model.joint(j).qposadr[0] for j in object_joint_names(model)]
        # The Scene's other free bodies (scene.EXTRA_OBJECTS), e.g. the cube next to the basin.
        self.extra_qadr = {name: model.joint(f"{name}_free").qposadr[0] for name in extra_object_names(model)}
        self.reset()

    def reset(self):
        scene.reset_to_home(self.model, self.data)

    def send(self, targets):
        for side, t in targets.items():
            self.data.ctrl[self.actuator[side]["arm"]] = t.arm_q
            self.data.ctrl[self.actuator[side]["hand"]] = t.hand_q
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)

    def measured(self):
        """{side: {"arm_q", "hand_q", "hand_base" (x y z qx qy qz qw)}, "object": (7,),
        "object_joints": (k,) the Object's joint positions (k = 0 for a rigid Object),
        "extra_objects": {name: (7,)} the poses of the Scene's other free bodies; for the flex bag
        also "object_vertices": (n, 3) its vertex positions, and "object" is their centroid and the
        rotation best fitting its rest shape (scene.bag_flex_pose)}"""
        out = {}
        for side in scene.SIDES:
            body = self.data.body(f"{side}/link_base")
            out[side] = {
                "arm_q": self.data.qpos[self.qadr[side]["arm"]].copy(),
                "hand_q": self.data.qpos[self.qadr[side]["hand"]].copy(),
                "hand_base": np.r_[body.xpos, body.xquat[1:], body.xquat[0]],
            }
        if self.flex:
            out["object_vertices"] = scene.bag_flex_vertices(self.model, self.data)
            out["object"] = scene.bag_flex_pose(self.model, out["object_vertices"])
        else:
            q = self.data.qpos[self.object_qadr:self.object_qadr + 7]
            out["object"] = np.r_[q[:3], q[4:7], q[3]]
        out["object_joints"] = self.data.qpos[self.object_joint_qadr].copy()
        out["extra_objects"] = {}
        for name, adr in self.extra_qadr.items():
            q = self.data.qpos[adr:adr + 7]
            out["extra_objects"][name] = np.r_[q[:3], q[4:7], q[3]]
        return out


def extra_object_names(model):
    """The Scene's free bodies besides the Object (scene.EXTRA_OBJECTS)."""
    names = {model.body(b).name for b in range(model.nbody)}
    return [n for extra in scene.EXTRA_OBJECTS.values() for n in extra if n in names]


def object_joint_names(model):
    """The Scene's Object joints besides its free joint, in scene.OBJECT_JOINTS order."""
    names = {model.joint(j).name for j in range(model.njnt)}
    # Variants of one Object (bag, bag_sealed, bag_original) share joint names: each joint once, in order.
    return list(dict.fromkeys(j for joints in scene.OBJECT_JOINTS.values() for j in joints if j in names))
