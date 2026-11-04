"""Fixed-object imitation (Training stage 2, CONTEXT.md): stage 1 plus the Object.

The Scene's Table becomes a static collider and its Object either a rigid object
(the cube, or the basin built from the Scene's geoms, basin.py) or an articulation
(the book, its cover on a passive hinge, book.py; the bag, bag.py); by default the one the
Reference was demonstrated with. Each episode puts the Object where the
Reference has it at the start frame (with the Reference's velocity, so a reset
mid-lift starts in the Demonstration's hands), and the Object's pose joins the
tracking, as in simtoolreal_newton:

* rewards: Gaussians of the Object's position and orientation error against the
  Reference (weights 0.8 / 0.4, widths 5 cm / 0.5 rad), on top of stage 1's;
* termination: the Object more than 12 cm off for grace_steps steps;
* observations: per Limb the Object's centre and 6D orientation in the Hand-base
  frame, appended after stage 1's (so stage-1 checkpoints expand with zeros).

An articulated Object (the book, the bag) also starts with its joints as in the
Reference, and adds, after everything above: the reward Gaussian of its joints' RMS
error against the Reference (weight 0.6, width 0.25 rad), an optional termination
on the worst joint's error, and the observations of its joints (position normalised
to the range, scaled velocity) and per Limb of the points the fingers lift it by in
the Hand-base frame: the book cover's fore-edge midpoint (the lip); the bag's two
short ends (bag.end_points: the tips of its rounded ends, or its seams), the +x end
first. The Object pose terms track its base body.

The bag (bag.py) is 6 rigid segments on 10 sprung passive joints with soft contacts;
the Table gets the Scene's priority 1 so the bag-Table contact stays hard.

The Object does not flip in the Demonstrations, so its orientation error is the
plain rotation angle (simtoolreal's cuboid symmetries are not needed).

basin_cube: the basin is the Object and the cube an extra free body (the Scene's
EXTRA_OBJECTS), spawned as a second rigid object and reset like the Object from
its own Reference track. It adds, after everything above: the Gaussians of the
cube's position and orientation error against its track (cfg cube_*), the
termination on its position error, and per Limb its centre and 6D orientation in
the Hand-base frame. The cube may land in the basin turned by 90 degrees, so its
orientation is the one of its 24 symmetries closest to the Reference's current
orientation (Object symmetry, as in Training stage 3), in rewards and observations.

Grasp recovery (cfg recovery_enabled, the basin only; recovery.py and
docs/adr/0003-recovery-per-hand-phase.md): each Hand gets its own Phase, Hand losses are
detected from the basin's Grip points (the middles of its grip bars), Forced releases and
Failure-state initializations perturb training, and a Recovery replaces the Object target
of the holding Hand and replays the lost Hand's approach. The observations append, last of
all, per Limb its Grip point in its Hand-base frame, its lost bit and its own Phase. Off,
none of it runs.

Step rewind (cfg rewind_enabled, basin_cube only; rewind.py and
docs/adr/0004-step-rewind-reward-set-down.md): the cube taken out of the basin by the
environment (a Failure-state initialization or a mid-episode removal) and at rest on the Table
starts a Set-down (the Reference suspended at its first frame, the cube untracked), then the
Phase returns to 0 with the Reference re-anchored to the cube and the basin (every Reference
read goes through ``ref``); a cube out the policy caused ends the episode. The observations
append, last of all, the Set-down bit. With rewind_mode "reverse"
(docs/adr/0006-step-rewind-reversed-phase.md) a Reversal (the Phase backward through the Reference,
the nominal rewards and terminations) and a Return home (the Hands to the first frame, no Object
term) replace the Set-down, and the observations append two bits (reversing, returning). Off, none
of it runs.
"""
from __future__ import annotations

import torch
from pxr import Work

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from isaaclab.sim.spawners.materials import RigidBodyMaterialBaseCfg

from bimanual_dg5fs import scene
from bimanual_training.basin import BasinCfg, grip_points_in_body
from bimanual_training.cuboid_symmetry import cuboid_rotation_symmetries
from bimanual_training.motion_imitation_cfg import PROTO_ENV, BimanualObjectImitationEnvCfg, object_observation_space
from bimanual_training.motion_imitation_env import BimanualMotionImitationEnv, gaussian
from bimanual_training.recovery import GraspRecovery
from bimanual_training.reference import reference_object
from bimanual_training.rewind import StepRewind
from bimanual_training.rotations import (
    normalize_canonical_quaternion,
    quat_conjugate,
    quat_multiply,
    quat_rotate,
    quat_rotate_inverse,
    quat_to_rotation_6d,
)


def rotation_angle(a, b):
    """Angle [rad] of the rotation between xyzw quaternions ``a`` and ``b``."""
    dot = (a * b).sum(dim=-1).abs().clamp(max=1.0)
    return 2.0 * torch.acos(dot)


TRAINED_OBJECTS = ("cube", "basin", "book", "basin_cube", "bag", "bag_sealed", "bag_original")
BASINS = ("basin", "basin_cube")
BAGS = ("bag", "bag_sealed", "bag_original")


def fore_edge_in_cover():
    """``(3,)`` the book cover's fore-edge midpoint in the cover body frame (scene.book_model)."""
    import numpy as np

    model = scene.book_model()
    geom = model.geom("book_front_cover").id
    if not np.allclose(model.geom_quat[geom], (1.0, 0.0, 0.0, 0.0)):
        raise ValueError("the book cover geom is expected aligned with its body")
    # The cover runs from the spine (the body origin) towards -x, to the fore-edge.
    position = model.geom_pos[geom]
    return torch.tensor([position[0] - model.geom_size[geom][0], position[1], position[2]])


class BimanualObjectImitationEnv(BimanualMotionImitationEnv):
    cfg: BimanualObjectImitationEnvCfg

    def __init__(self, cfg: BimanualObjectImitationEnvCfg, render_mode: str | None = None, **kwargs):
        demonstrated = reference_object(cfg.reference)
        if cfg.object is None:
            cfg.object = demonstrated
        if cfg.object not in TRAINED_OBJECTS:
            raise ValueError(f"Object {cfg.object!r} is not supported for training; choose one of {TRAINED_OBJECTS}")
        if cfg.object != demonstrated:
            print(f"[object imitation] warning: Object {cfg.object!r}, but the Reference {cfg.reference!r} "
                  f"was demonstrated with the {demonstrated}", flush=True)
        self.object_joint_names = scene.OBJECT_JOINTS[cfg.object]
        # The same joints as the articulation names them (Newton merges the bag's two hinges at a
        # junction into one D6 joint, bag.backend_joint_names).
        if cfg.object in BAGS:
            from bimanual_training.bag import backend_joint_names

            self.object_backend_joint_names = tuple(backend_joint_names(cfg.object))
        else:
            self.object_backend_joint_names = self.object_joint_names
        self.articulated = bool(self.object_joint_names)
        # The Scene's other free bodies (the cube beside the basin), name -> RigidObject.
        self.extra_object_names = tuple(scene.EXTRA_OBJECTS.get(cfg.object, ()))
        if set(self.extra_object_names) - {"cube"}:
            raise ValueError(f"extra free bodies {self.extra_object_names}: only the cube is supported")
        self.extra_objects = {}
        if cfg.recovery_enabled and cfg.object != "basin":
            raise ValueError(f"grasp recovery is implemented for the basin only, not the {cfg.object}")
        if cfg.rewind_enabled and cfg.object != "basin_cube":
            raise ValueError(f"the Step rewind is implemented for basin_cube only, not the {cfg.object}")
        if self.articulated or self.extra_object_names or cfg.recovery_enabled:
            cfg.observation_space = object_observation_space(cfg.object, cfg.recovery_enabled, cfg.rewind_enabled,
                                                             cfg.rewind_mode)
        self.recovery = None
        self.rewind = None
        # Before the simulation (and its MuJoCo-Warp solver) is created from cfg.sim.
        if self.extra_object_names:
            cfg.sim.physics.solver_cfg.nconmax = cfg.basin_cube_nconmax
        if cfg.object in BAGS:
            cfg.sim.physics.solver_cfg.nconmax = cfg.bag_nconmax
        self.cube_symmetries = cuboid_rotation_symmetries((cfg.object_size_m / 2.0,) * 3).to(
            str(cfg.sim.device), torch.float32)
        super().__init__(cfg, render_mode, **kwargs)
        if self.articulated:
            self._resolve_object_joints()
        if cfg.object == "basin":
            # The rigid basin's Grip points are fixed in its root body (grip_points()).
            self.grip_bodies = None
            self.grip_in_body = torch.tensor(grip_points_in_body(), device=self.device)           # (2, 3)
        if cfg.recovery_enabled:
            self.recovery = GraspRecovery(self)
        if cfg.rewind_enabled:
            self.rewind = StepRewind(self)

    # ------------------------------------------------------------------ scene

    def _object_spawn_cfg(self):
        cfg = self.cfg
        material = RigidBodyMaterialBaseCfg(static_friction=cfg.object_friction,
                                            dynamic_friction=cfg.object_friction, restitution=0.0)
        if cfg.object in BASINS:
            return BasinCfg(spawn_path=f"{PROTO_ENV}/Object", physics_material=material,
                            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                            collision_props=sim_utils.CollisionPropertiesCfg())
        return self._cube_spawn_cfg("Object")

    def _cube_spawn_cfg(self, prim):
        """The Scene's cube (OBJECT_SIZE, OBJECT_MASS) at ``{env_0}/{prim}``: the Object, or the
        extra free body beside the basin."""
        cfg = self.cfg
        material = RigidBodyMaterialBaseCfg(static_friction=cfg.object_friction,
                                            dynamic_friction=cfg.object_friction, restitution=0.0)
        return sim_utils.CuboidCfg(
            spawn_path=f"{PROTO_ENV}/{prim}",
            size=(cfg.object_size_m,) * 3,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=cfg.object_mass_kg),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=material,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.85, 0.30, 0.25)),
        )

    def _spawn_extras(self):
        cfg = self.cfg
        half = [s / 2.0 for s in scene.TABLE_SIZE]
        table = sim_utils.CuboidCfg(
            size=tuple(scene.TABLE_SIZE),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=RigidBodyMaterialBaseCfg(static_friction=cfg.table_friction,
                                                      dynamic_friction=cfg.table_friction, restitution=0.0),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.45, 0.35)),
        )
        table.func(f"{PROTO_ENV}/Table", table,
                   translation=(scene.TABLE_CENTER_XY[0], scene.TABLE_CENTER_XY[1], scene.TABLE_TOP_Z - half[2]))
        if cfg.object in BAGS:
            # As in the Scene: the Table keeps its own hard contact with the soft bag (priority 1).
            from pxr import Usd, UsdPhysics

            from isaaclab.sim.utils import get_current_stage

            from bimanual_training.bag import harden_against_bag

            stage = get_current_stage()
            for prim in Usd.PrimRange(stage.GetPrimAtPath(f"{PROTO_ENV}/Table")):
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    harden_against_bag(stage, str(prim.GetPath()))
        if cfg.object in BASINS and Work.GetConcurrencyLimit() != 1:
            # launch.py explains; set by importing bimanual_training.launch before pxr.
            raise RuntimeError("the basin needs PXR_WORK_THREAD_LIMIT=1 set before pxr is imported "
                               "(bimanual_training/launch.py): parallel USD parsing of its 55 colliders "
                               "corrupts the heap")
        start = self.reference.object_pose[0].tolist()
        if self.articulated:
            self._spawn_articulated_object(start)
            return
        self.object = RigidObject(RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Object",
            spawn=self._object_spawn_cfg(),
            init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(start[:3]), rot=tuple(start[3:7])),
        ))
        self._spawn_extra_objects()

    def _spawn_extra_objects(self):
        missing = [name for name in self.extra_object_names if name not in self.reference.extra_objects]
        if missing:
            raise ValueError(f"the Reference {self.cfg.reference!r} has no track of {missing}: rebuild it with "
                             "scripts/build_reference.py from a Demonstration of the "
                             f"{self.cfg.object}")
        for name in self.extra_object_names:
            start = getattr(self.reference, f"{name}_pose")[0].tolist()
            prim = name.capitalize()
            self.extra_objects[name] = RigidObject(RigidObjectCfg(
                prim_path="{ENV_REGEX_NS}/" + prim,
                spawn=self._cube_spawn_cfg(prim),
                init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(start[:3]), rot=tuple(start[3:7])),
            ))

    def _spawn_articulated_object(self, start):
        """The book or the bag: its base free-floating, its joints passive (no actuator, no drive)."""
        from bimanual_training.bag import BagCfg
        from bimanual_training.book import BookCfg

        if self.reference.object_joints != len(self.object_joint_names):
            raise ValueError(f"the Reference {self.cfg.reference!r} has {self.reference.object_joints} Object joints, "
                             f"the {self.cfg.object} {list(self.object_joint_names)}: rebuild it with "
                             "scripts/build_reference.py")
        joint_q = self.reference.object_joint_q[0].tolist()
        self.object = Articulation(ArticulationCfg(
            prim_path="{ENV_REGEX_NS}/Object",
            spawn=(BagCfg(spawn_path=f"{PROTO_ENV}/Object", object_name=self.cfg.object,
                          rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                          collision_props=sim_utils.CollisionPropertiesCfg())
                   if self.cfg.object in BAGS else
                   BookCfg(spawn_path=f"{PROTO_ENV}/Object", rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                           collision_props=sim_utils.CollisionPropertiesCfg())),
            init_state=ArticulationCfg.InitialStateCfg(
                pos=tuple(start[:3]), rot=tuple(start[3:7]),
                joint_pos={f"^{name}$": q for name, q in zip(self.object_backend_joint_names, joint_q)},
                joint_vel={".*": 0.0}),
            actuators={},
            joint_ordering=list(self.object_backend_joint_names),
            soft_joint_pos_limit_factor=1.0,
        ))

    def _resolve_object_joints(self):
        if list(self.object.joint_names) != list(self.object_backend_joint_names):
            raise ValueError(f"Object joints {self.object.joint_names}, expected {self.object_backend_joint_names}")
        limits = self.object.data.joint_pos_limits.torch[0].clone()
        self.object_joint_lower, self.object_joint_upper = limits[:, 0], limits[:, 1]
        # Each joint is the Scene's (its range identifies it: the bag's bends and twists differ).
        scene_ranges = torch.tensor([scene.object_joint_ranges(self.cfg.object)[name] for name in self.object_joint_names],
                                    device=limits.device, dtype=limits.dtype)
        if not torch.allclose(limits, scene_ranges, atol=1e-4):
            raise ValueError(f"Object joint ranges {limits.tolist()}, the Scene's {scene_ranges.tolist()}")
        # The points the fingers lift the Object by, each on one of its bodies (GRIP_POINTS in
        # motion_imitation_cfg): the book's cover fore-edge; the bag's two short ends.
        if self.cfg.object in BAGS:
            from bimanual_training.bag import end_points

            grips = end_points(self.cfg.object)
        else:
            grips = [("book_cover", fore_edge_in_cover())]
        self.grip_bodies = [self.object.find_bodies(f"^{body}$")[0][0] for body, _ in grips]
        self.grip_in_body = torch.stack([point for _, point in grips]).to(self.device, torch.float32)   # (K, 3)

    def _register_extras(self):
        if self.articulated:
            self.scene.articulations["object"] = self.object
        else:
            self.scene.rigid_objects["object"] = self.object
        for name, body in self.extra_objects.items():
            self.scene.rigid_objects[name] = body

    def _reset_extras(self, env_ids, start):
        pose = self.ref("object_pose", start, env_ids).clone()
        pose[:, :3] += self.scene.env_origins[env_ids]
        ids = env_ids.to(torch.int32)
        self.object.write_root_pose_to_sim_index(root_pose=pose.contiguous(), env_ids=ids)
        self.object.write_root_velocity_to_sim_index(
            root_velocity=self.ref("object_velocity", start, env_ids).contiguous(), env_ids=ids)
        if self.articulated:
            self.object.write_joint_state_to_sim_index(
                position=self.ref("object_joint_q", start, env_ids).contiguous(),
                velocity=self.ref("object_joint_dq", start, env_ids).contiguous(), env_ids=ids)
        for name, body in self.extra_objects.items():
            pose = self.ref(f"{name}_pose", start, env_ids).clone()
            pose[:, :3] += self.scene.env_origins[env_ids]
            body.write_root_pose_to_sim_index(root_pose=pose.contiguous(), env_ids=ids)
            body.write_root_velocity_to_sim_index(
                root_velocity=self.ref(f"{name}_velocity", start, env_ids).contiguous(), env_ids=ids)
        if self.recovery is not None:
            self.recovery.reset(env_ids, start)
        if self.rewind is not None:
            self.rewind.reset(env_ids, start)

    # ------------------------------------------------------------------ state

    def ref(self, key, index, env_ids=None):
        if self.rewind is None:
            return super().ref(key, index, env_ids)
        # The Step rewind: the first frame in a Set-down, the re-anchored Reference after it.
        return self.rewind.ref(key, index, env_ids)

    def object_pose(self):
        """Object position ``(N, 3)`` in the env frame and orientation ``(N, 4)`` xyzw."""
        pose = self.object.data.root_link_pose_w.torch
        return pose[:, 0:3] - self.scene.env_origins, normalize_canonical_quaternion(pose[:, 3:7])

    def cube_pose(self):
        """The cube beside the basin: position ``(N, 3)`` in the env frame and orientation ``(N, 4)``
        xyzw, the one of its 24 symmetries closest to the Reference's current orientation."""
        pose = self.extra_objects["cube"].data.root_link_pose_w.torch
        quat = normalize_canonical_quaternion(pose[:, 3:7])
        reference = normalize_canonical_quaternion(self.ref("cube_pose", self.reference_index)[:, 3:7])
        count = len(self.cube_symmetries)
        candidates = quat_multiply(quat.unsqueeze(1).expand(-1, count, -1),
                                   self.cube_symmetries.unsqueeze(0).expand(len(quat), -1, -1))     # (N, 24, 4)
        best = (candidates * reference.unsqueeze(1)).sum(-1).abs().argmax(dim=1)
        chosen = candidates[torch.arange(len(quat), device=self.device), best]
        return pose[:, 0:3] - self.scene.env_origins, normalize_canonical_quaternion(chosen)

    def cube_state(self):
        """The cube beside the basin as simulated: position ``(N, 3)`` in the env frame, xyzw orientation
        ``(N, 4)`` (not symmetry-chosen) and linear velocity ``(N, 3)``."""
        body = self.extra_objects["cube"]
        pose = body.data.root_link_pose_w.torch
        return (pose[:, 0:3] - self.scene.env_origins, normalize_canonical_quaternion(pose[:, 3:7]),
                body.data.root_com_lin_vel_w.torch)

    def object_linear_velocity(self):
        """``(N, 3)`` the Object's linear velocity [m/s]."""
        return self.object.data.root_com_lin_vel_w.torch

    def write_cube_pose(self, env_ids, pose):
        """Put the cube of ``env_ids`` at ``pose`` ``(M, 7)`` (env frame, xyzw) at rest (the Step rewind's removal)."""
        world = pose.clone()
        world[:, :3] += self.scene.env_origins[env_ids]
        ids = env_ids.to(torch.int32)
        body = self.extra_objects["cube"]
        body.write_root_pose_to_sim_index(root_pose=world.contiguous(), env_ids=ids)
        body.write_root_velocity_to_sim_index(root_velocity=torch.zeros((len(env_ids), 6), device=self.device),
                                              env_ids=ids)

    def object_joint_q(self):
        """``(N, J)`` an articulated Object's joint positions [rad]."""
        return self.object.data.joint_pos.torch

    def grip_points(self):
        """``(N, K, 3)`` the Object's Grip points in the env frame: the book cover's fore-edge midpoint
        (K = 1); the bag's +x and -x short ends (K = 2); the basin's two grip bars, the left Hand's
        first (K = 2)."""
        if self.grip_bodies is None:
            # A rigid Object (the basin): its Grip points are fixed in its root body.
            root = self.object.data.root_link_pose_w.torch.unsqueeze(1)
            bodies = root.expand(-1, len(self.grip_in_body), -1)                                     # (N, K, 7)
        else:
            bodies = self.object.data.body_link_pose_w.torch[:, self.grip_bodies]                    # (N, K, 7)
        quat = normalize_canonical_quaternion(bodies[..., 3:7])
        return (bodies[..., 0:3] - self.scene.env_origins.unsqueeze(1)
                + quat_rotate(quat, self.grip_in_body.expand_as(bodies[..., 0:3])))

    @staticmethod
    def _in_hand_frames(position, quat, palm_position, palm_quat):
        """``(N, 2 * 9)``: a body's centre and 6D orientation in each Limb's Hand-base frame."""
        centre = quat_rotate_inverse(palm_quat, position.unsqueeze(1) - palm_position)                 # (N, 2, 3)
        orientation = quat_multiply(quat_conjugate(palm_quat), quat.unsqueeze(1).expand_as(palm_quat))
        per_limb = torch.cat((centre, quat_to_rotation_6d(normalize_canonical_quaternion(orientation))), dim=-1)
        return per_limb.flatten(1)

    def _extra_observations(self):
        observation = self._object_observations()
        if self.recovery is not None:
            # Last of all, so a checkpoint trained without grasp recovery expands with zeros.
            observation = torch.cat((observation, self.recovery.observations()), dim=1)
        if self.rewind is not None:
            # Last of all too: the Set-down bit (rewind_mode "reverse": the reversing and returning bits).
            observation = torch.cat((observation, self.rewind.observations()), dim=1)
        return observation

    def _object_observations(self):
        object_position, object_quat = self.object_pose()
        palm_position, palm_quat = self.palm_pose()
        observation = self._in_hand_frames(object_position, object_quat, palm_position, palm_quat)
        if self.extra_objects:
            # Last, after every other Object's layout: a stage-1 checkpoint still expands with zeros.
            observation = torch.cat((observation, self._in_hand_frames(*self.cube_pose(), palm_position, palm_quat)),
                                    dim=1)
        if not self.articulated:
            return observation
        # Appended after the rigid Objects' layout, so a stage-1 checkpoint still expands with zeros.
        q = self.object_joint_q()
        normalised = (2.0 * (q - self.object_joint_lower) / (self.object_joint_upper - self.object_joint_lower)
                      - 1.0).clamp(-1.0, 1.0)
        velocity = self.object.data.joint_vel.torch * self.cfg.object_joint_velocity_scale
        grips = self.grip_points()                                                                    # (N, K, 3)
        count = grips.shape[1]
        lip = quat_rotate_inverse(palm_quat.unsqueeze(2).expand(-1, -1, count, -1),
                                  grips.unsqueeze(1) - palm_position.unsqueeze(2))                    # (N, 2, K, 3)
        return torch.cat((observation, normalised, velocity, lip.flatten(1)), dim=1)

    def _object_errors(self):
        index = self.reference_index
        position, quat = self.object_pose()
        reference = self.ref("object_pose", index)
        position_error = (position - reference[:, :3]).norm(dim=-1)
        orientation_error = rotation_angle(quat, normalize_canonical_quaternion(reference[:, 3:7]))
        return position_error, orientation_error

    def _cube_errors(self):
        position, quat = self.cube_pose()
        reference = self.ref("cube_pose", self.reference_index)
        return (position - reference[:, :3]).norm(dim=-1), rotation_angle(quat, normalize_canonical_quaternion(
            reference[:, 3:7])), position

    # --------------------------------------------------- rewards, terminations

    def _compute_metrics(self):
        reward, metrics, palm_error, hand_error = super()._compute_metrics()
        cfg = self.cfg
        position_error, orientation_error = self._object_errors()
        tracked_error, orientation_weight = position_error, cfg.object_orientation_weight
        if self.recovery is not None:
            # In a Recovery the Object target is the holding Hand's Grip point kept where it was at
            # the loss (same weight and width), and the Object's orientation is not scored.
            recovering = self.recovery.in_recovery
            tracked_error = torch.where(recovering, self.recovery.held_grip_error(), position_error)
            orientation_weight = orientation_weight * (~recovering).float()
            metrics.update(self.recovery.metrics())
        position_std, orientation_std = cfg.object_position_std_m, cfg.object_orientation_std_rad
        if self.rewind is not None:
            # A Set-down may score the basin with wider Gaussians (None: the nominal ones, as is).
            position_std = self.rewind.setdown_std(position_std, cfg.rewind_setdown_object_std_m)
            orientation_std = self.rewind.setdown_std(orientation_std, cfg.rewind_setdown_object_orientation_std_rad)
        position_reward = gaussian(tracked_error.square(), position_std)
        orientation_reward = gaussian(orientation_error.square(), orientation_std)
        reverse = self.rewind is not None and self.rewind.reverse
        if reverse:
            # The Return home has no Object term (the Reference is suspended).
            position_reward = torch.where(self.rewind.returning, 0.0, position_reward)
            orientation_reward = torch.where(self.rewind.returning, 0.0, orientation_reward)
        reward = reward + cfg.object_position_weight * position_reward + orientation_weight * orientation_reward
        if reverse:
            # The Return home's dense term (None when its weight is 0); the Set-down's terms are not used.
            progress = self.rewind.home_progress()
            if progress is not None:
                reward = reward + cfg.rewind_home_progress_weight * progress
                metrics["reward_rewind_home_progress"] = progress
        elif self.rewind is not None:
            # The dense Set-down term (None when its weight is 0).
            progress = self.rewind.setdown_progress(position_error, palm_error)
            if progress is not None:
                reward = reward + cfg.rewind_setdown_progress_weight * progress
                metrics["reward_rewind_setdown_progress"] = progress
            # The release term and the one-time exit bonus / timeout penalty (None when off).
            release = self.rewind.setdown_release()
            if release is not None:
                reward = reward + cfg.rewind_setdown_release_weight * release
                metrics["reward_rewind_setdown_release"] = release
            event = self.rewind.event_reward()
            if event is not None:
                reward = reward + event
                metrics["reward_rewind_event"] = event
        object_height = self.object_pose()[0][:, 2]
        metrics.update({
            "reward_object_position": position_reward,
            "reward_object_orientation": orientation_reward,
            "object_position_error_m": position_error,
            "object_orientation_error_rad": orientation_error,
            "object_height_m": object_height,
        })
        # The Object termination tests the tracked error (in a Recovery, the held Grip point's).
        self._object_position_error = tracked_error
        if self.articulated:
            joint_error = self.object_joint_q() - self.ref("object_joint_q", self.reference_index)       # (N, J)
            joint_reward = gaussian(joint_error.square().mean(-1), cfg.object_joint_std_rad)
            reward = reward + cfg.object_joint_weight * joint_reward
            self._object_joint_error = joint_error.abs().amax(dim=-1)
            metrics.update({
                "reward_object_joint": joint_reward,
                "object_joint_error_rad": self._object_joint_error,
                "object_joint_q_rad": self.object_joint_q()[:, 0],
            })
        if self.extra_objects:
            cube_error, cube_angle, cube_position = self._cube_errors()
            cube_position_reward = gaussian(cube_error.square(), cfg.cube_position_std_m)
            cube_orientation_reward = gaussian(cube_angle.square(), cfg.cube_orientation_std_rad)
            if self.rewind is not None:
                # The cube is not tracked while it is awaited at rest or in a Set-down.
                untracked = self.rewind.cube_untracked()
                cube_position_reward = torch.where(untracked, 0.0, cube_position_reward)
                cube_orientation_reward = torch.where(untracked, 0.0, cube_orientation_reward)
                metrics.update(self.rewind.metrics())
            reward = (reward + cfg.cube_position_weight * cube_position_reward
                      + cfg.cube_orientation_weight * cube_orientation_reward)
            basin_position = self.object_pose()[0]
            metrics.update({
                "reward_cube_position": cube_position_reward,
                "reward_cube_orientation": cube_orientation_reward,
                "cube_position_error_m": cube_error,
                "cube_orientation_error_rad": cube_angle,
                "cube_height_m": cube_position[:, 2],
                # The cube's centre above the basin's bottom and its horizontal distance from the
                # basin's axis: in the basin when under the bottom radius and above the bottom.
                "cube_above_basin_m": cube_position[:, 2] - basin_position[:, 2],
                "cube_basin_distance_m": (cube_position[:, :2] - basin_position[:, :2]).norm(dim=-1),
            })
            self._cube_position_error = cube_error
        return reward, metrics, palm_error, hand_error

    # ---------------------------------------------- grasp recovery: per-Hand Phase hooks

    def _choose_start(self, env_ids, start):
        if self.rewind is not None:
            return self.rewind.choose_start(env_ids, start)
        if self.recovery is None:
            return start
        return self.recovery.choose_start(env_ids, start)

    def _initial_joints(self, env_ids, q, dq):
        if self.rewind is not None:
            # A Restart initialization's perturbed joints (rewind_restart_*_noise_rad).
            return self.rewind.initial_joints(env_ids, q, dq)
        return q, dq

    def _advance_phase(self):
        if self.rewind is not None:
            self.rewind.advance()
            return
        if self.recovery is None:
            super()._advance_phase()
            return
        self.recovery.advance()

    def _limb_ref(self, key):
        if self.recovery is None:
            return super()._limb_ref(key)
        return self.recovery.limb_ref(key)

    def _following_index(self):
        if self.rewind is not None and self.rewind.reverse:
            # The feed-forward replay follows the Reversal backward and holds in the Return home.
            return self.rewind.following()
        return super()._following_index()

    def _palm_keypoint_std(self):
        nominal = super()._palm_keypoint_std()
        if self.rewind is not None and self.rewind.reverse:
            # The Return home's width (the first frame is 15-25 cm away when it begins).
            return self.rewind.home_std(nominal, self.cfg.rewind_home_palm_std_m).unsqueeze(1)
        if self.rewind is None or self.cfg.rewind_setdown_palm_std_m is None:
            return nominal
        return self.rewind.setdown_std(nominal, self.cfg.rewind_setdown_palm_std_m).unsqueeze(1)

    def _hand_position_std(self):
        nominal = super()._hand_position_std()
        if self.rewind is not None and self.rewind.reverse:
            return self.rewind.home_std(nominal, self.cfg.rewind_home_hand_std_rad).unsqueeze(1)
        if self.rewind is None or self.cfg.rewind_setdown_hand_std_rad is None:
            return nominal
        return self.rewind.setdown_std(nominal, self.cfg.rewind_setdown_hand_std_rad).unsqueeze(1)

    def _limb_violations(self, palm_error, hand_error):
        if self.rewind is not None:
            return self.rewind.limb_violations(*super()._limb_violations(palm_error, hand_error))
        if self.recovery is None:
            return super()._limb_violations(palm_error, hand_error)
        palm, hand = self.recovery.limb_violations(palm_error > self.cfg.palm_keypoint_threshold_m,
                                                   hand_error > self.cfg.hand_position_threshold_rad)
        return palm.any(dim=1), hand.any(dim=1)

    def _extra_termination(self):
        if self.rewind is not None:
            return self.rewind.termination()
        return None if self.recovery is None else self.recovery.termination()

    def _override_twist(self, twist):
        if self.recovery is None:
            return twist
        return self.recovery.override_twist(twist)

    def _override_targets(self):
        if self.recovery is not None:
            self.recovery.override_targets()

    def _add_extras(self, extras):
        if self.recovery is not None:
            extras["recovery"] = self.recovery.extras()
        if self.rewind is not None:
            extras["rewind"] = self.rewind.extras()

    def _log_episodes(self, done, log):
        if self.recovery is not None:
            self.recovery.log_episodes(done, self._early, log)
        if self.rewind is not None:
            self.rewind.log_episodes(done, self._early, log)

    def _extra_violation(self):
        violation = self._object_position_error > self.cfg.object_position_threshold_m
        if self.recovery is not None:
            # A Forced release drops the basin on purpose: until its Hand loss starts a Recovery (or
            # its loss window closes) the Object's own track does not end the episode.
            violation = violation & ~(self.recovery.loss_allowed() & ~self.recovery.in_recovery)
        if self.articulated and self.cfg.object_joint_threshold_rad is not None:
            violation = violation | (self._object_joint_error > self.cfg.object_joint_threshold_rad)
        # A blown-up Object ends its episode like a blown-up Limb does.
        pose = self.object.data.root_link_pose_w.torch
        finite = torch.isfinite(pose).all(dim=1)
        if self.articulated:
            finite = finite & torch.isfinite(self.object_joint_q()).all(dim=1)
        if self.extra_objects:
            violation = violation | (self._cube_position_error > self.cfg.cube_position_threshold_m)
            if self.rewind is not None:
                # In a Set-down (a Return home) the Object and the cube terminations are replaced by its own
                # (rewind.py); while the removed cube is awaited at rest (and in a Reversal) the cube's is off.
                untracked = self.rewind.cube_untracked()
                basin = self._object_position_error > self.cfg.object_position_threshold_m
                violation = torch.where(untracked, basin & ~self.rewind.suspended(), violation)
            for body in self.extra_objects.values():
                finite = finite & torch.isfinite(body.data.root_link_pose_w.torch).all(dim=1)
        return violation | ~finite
