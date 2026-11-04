"""Isaac Lab configuration of the Motion imitation Training stage (CONTEXT.md).

Both Limbs, no Table and no Object. Physics mirrors the MuJoCo Scene the
Demonstrations were recorded in (bimanual_dg5fs/scene.py): 2 ms steps,
implicitfast, elliptic cones, gravity compensation on the Limbs, the Scene's
position drives. Task settings follow simtoolreal_newton's motion imitation.
"""
from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_newton.sim.schemas import MujocoRigidBodyPropertiesCfg

from bimanual_dg5fs import scene
from bimanual_training import limbs

PROTO_ENV = "/World/envs/env_0"
CONTROL_DT = 0.02           # one control step per Reference frame (50 Hz)
SUBSTEPS = 10               # 2 ms physics, the Scene's timestep
OBSERVATIONS_PER_LIMB = 3 * limbs.NUM_JOINTS + 3 + 6 + 15
ACTIONS_PER_LIMB = 6 + limbs.NUM_HAND
# Training stage 2: per Limb the Object's centre and 6D orientation in the Hand-base frame.
OBJECT_OBSERVATIONS_PER_LIMB = 3 + 6
# An articulated Object adds, after those, each of its joints' position and velocity and, per
# Limb, the points the fingers lift it by in the Hand-base frame: the book's cover fore-edge
# midpoint; the bag's two short ends (the tips of its rounded ends, or its seams).
GRIP_OBSERVATIONS_PER_LIMB = 3
# The rigid basin has Grip points too, its two grip bars (one per Hand, the left Hand's first); they
# are observed only with grasp recovery (below), not in the articulated Objects' layout.
GRIP_POINTS = {"book": 1, "bag": 2, "bag_sealed": 2, "bag_original": 2, "basin": 2}
# A Scene with extra free bodies (scene.EXTRA_OBJECTS: the cube beside the basin) appends,
# last, per extra body and Limb its centre and 6D orientation in the Hand-base frame.
EXTRA_OBJECT_OBSERVATIONS_PER_LIMB = 3 + 6
# Grasp recovery (recovery_enabled) appends, very last, per Limb: its own Grip point in its
# Hand-base frame (3), its lost bit (1) and its own Phase (1), which differs from the observed
# Phase only for the lost Hand of a Recovery.
RECOVERY_OBSERVATIONS_PER_LIMB = 3 + 1 + 1
# The Step rewind (rewind_enabled, basin_cube) appends, very last, for both Limbs: in rewind_mode
# "setdown" the Set-down bit (1 while a Set-down is in progress); in rewind_mode "reverse"
# (docs/adr/0006) two bits, reversing (1 during the Reversal) and returning (1 during the Return home).
REWIND_OBSERVATIONS = 1
REWIND_MODES = {"setdown": REWIND_OBSERVATIONS, "reverse": 2}


def rewind_observations(rewind_mode="setdown"):
    """The number of Step-rewind observations (bits) appended in ``rewind_mode``."""
    if rewind_mode not in REWIND_MODES:
        raise ValueError(f"rewind_mode {rewind_mode!r}: one of {tuple(REWIND_MODES)}")
    return REWIND_MODES[rewind_mode]


def object_observation_space(object_name, recovery_enabled=False, rewind_enabled=False, rewind_mode="setdown"):
    """Training stage 2's observation size with the Object ``object_name`` (bimanual_dg5fs.scene.OBJECTS),
    with grasp recovery's observations when ``recovery_enabled`` and the Step rewind's (in ``rewind_mode``)
    when ``rewind_enabled``."""
    size = 2 * OBSERVATIONS_PER_LIMB + 1 + 2 * OBJECT_OBSERVATIONS_PER_LIMB
    joints = len(scene.OBJECT_JOINTS[object_name])
    if joints:
        size += 2 * joints + 2 * GRIP_OBSERVATIONS_PER_LIMB * GRIP_POINTS[object_name]
    size += 2 * EXTRA_OBJECT_OBSERVATIONS_PER_LIMB * len(scene.EXTRA_OBJECTS.get(object_name, ()))
    if recovery_enabled:
        size += 2 * RECOVERY_OBSERVATIONS_PER_LIMB
    if rewind_enabled:
        size += rewind_observations(rewind_mode)
    return size


def student_observation_layout(object_name=None, recovery_enabled=False, rewind_enabled=False, appended=0,
                               rewind_mode="setdown"):
    """``(kept, privileged, binary)``: the Teacher's observation indices a Student observes, those it does
    not (the privileged inputs, docs/adr/0005-recurrent-student-distilled-without-phase.md) and, per
    privileged index, whether it is a bit.

    ``object_name`` None is Training stage 1 (no Object); ``appended`` values come after everything
    (stage 3's observed placement). The privileged inputs are computed by the environment, not sensed:
    the shared Phase; with grasp recovery the lost bits and the per-Hand Phases, in the order
    [Phase, lost left, lost right, Phase left, Phase right]; with the Step rewind, last, its bits (the
    Set-down bit; in rewind_mode "reverse" the reversing and returning bits)."""
    total = (2 * OBSERVATIONS_PER_LIMB + 1 if object_name is None
             else object_observation_space(object_name, recovery_enabled, rewind_enabled, rewind_mode)) + appended
    privileged, binary = [2 * OBSERVATIONS_PER_LIMB], [False]
    if recovery_enabled:
        # Per Limb: Grip point (3), lost bit, own Phase, after everything but the Set-down bit.
        start = object_observation_space(object_name)
        privileged += [start + limb * RECOVERY_OBSERVATIONS_PER_LIMB + 3 for limb in range(2)]
        privileged += [start + limb * RECOVERY_OBSERVATIONS_PER_LIMB + 4 for limb in range(2)]
        binary += [True, True, False, False]
    if rewind_enabled:
        end = object_observation_space(object_name, recovery_enabled, True, rewind_mode)
        bits = rewind_observations(rewind_mode)
        privileged += list(range(end - bits, end))
        binary += [True] * bits
    dropped = set(privileged)
    return [i for i in range(total) if i not in dropped], privileged, binary


def limb_prim(side):
    return f"{side.capitalize()}Limb"


def make_limb_cfg(side) -> ArticulationCfg:
    usd = limbs.usd_path(side)
    if not usd.is_file():
        raise FileNotFoundError(f"{usd} does not exist; run training/scripts/convert_urdf.py once")
    stiffness, damping, effort, armature = limbs.drive_gains()

    def group(names):
        return ImplicitActuatorCfg(
            joint_names_expr=list(names),
            stiffness={n: stiffness[n] for n in names},
            damping={n: damping[n] for n in names},
            effort_limit_sim={n: effort[n] for n in names},
            armature={n: armature[n] for n in names},
        )

    position, rotation = limbs.base_pose(side)
    return ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/" + limb_prim(side),
        spawn=sim_utils.UsdFileCfg(
            spawn_path=f"{PROTO_ENV}/{limb_prim(side)}",
            usd_path=str(usd),
            make_uninstanceable=True,
            # The Scene's Limbs run with gravity compensation (gravcomp = 1).
            rigid_props=MujocoRigidBodyPropertiesCfg(disable_gravity=True, gravcomp=1.0),
        ),
        init_state=ArticulationCfg.InitialStateCfg(pos=position, rot=rotation, joint_vel={".*": 0.0}),
        actuators={"arm": group(limbs.ARM_JOINTS), "hand": group(limbs.HAND_JOINTS)},
        joint_ordering=list(limbs.JOINTS),
        soft_joint_pos_limit_factor=1.0,
    )


@configclass
class BimanualMotionImitationEnvCfg(DirectRLEnvCfg):
    decimation: int = 1
    episode_length_s: float = 30.0          # replaced by the Reference length in the environment
    action_space: int = 2 * ACTIONS_PER_LIMB
    observation_space: int = 2 * OBSERVATIONS_PER_LIMB + 1
    state_space: int = 0

    sim: SimulationCfg = SimulationCfg(
        dt=CONTROL_DT,
        render_interval=1,
        gravity=(0.0, 0.0, -9.81),
        physics=NewtonCfg(
            solver_cfg=MJWarpSolverCfg(
                njmax=400, nconmax=64, iterations=100, ls_iterations=50, solver="newton",
                integrator="implicitfast", cone="elliptic", impratio=10.0,
                # MuJoCo's own collision detection, as in the Scene the Demonstrations were
                # recorded in. It also honours nconmax / njmax per world: Newton's pipeline
                # sizes them from every shape pair the two Limbs could form (3400 contacts,
                # 17340 constraint rows per world, 18 GB at 4096 envs).
                use_mujoco_contacts=True,
            ),
            num_substeps=SUBSTEPS,
            use_cuda_graph=True,
        ),
    )
    # 1024, not simtoolreal's 4096: on the RTX 4090 throughput is already near its
    # ceiling here (512: 19k steps/s, 1024: 24k) and setup peaks at 11.6 GB; 4096
    # passed 17 GB and froze the desktop that shares the GPU.
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=1024, env_spacing=3.5, replicate_physics=True)

    # Filled by the environment when None, so the class loads without the USDs.
    left_limb: ArticulationCfg | None = None
    right_limb: ArticulationCfg | None = None

    # Training stage (CONTEXT.md): 1 Motion imitation, 2 Fixed-object imitation.
    stage: int = 1
    reference: str = "lift_cube"
    # Reference state initialization: this fraction of the episodes starts at the
    # Reference's first frame, the rest at a uniform frame. Uniform starts alone leave
    # the opening the least trained part of the Reference: only episodes started
    # before a frame ever see it. (simtoolreal_newton: rsi_early_probability 0.2.)
    rsi_start_probability: float = 0.2
    # Not None: every episode starts at this frame instead (evaluation).
    rsi_start_index: int | None = None
    # The observed Phase is reference_index / phase_last_index. None: the Reference's last index, unless
    # its sidecar has phase_last_index_of_source (a Reference cut short by scripts/truncate_reference.py
    # keeps its source's Phase mapping, so a policy trained on the source sees the same Phase at each
    # frame); the environment writes the value it uses back here.
    phase_last_index: int | None = None

    # --- actions (simtoolreal_newton control) ---------------------------------
    # Hand-base twist in the world frame, at |action| = 1, saturated keeping its direction.
    arm_translation_speed_m_per_s: float = 0.40
    arm_rotation_speed_rad_per_s: float = 1.0
    ik_damping: float = 0.02
    ik_max_joint_delta_rad: float = 0.05
    # Hand targets: default + scale * action (the default is the Reference's mean hand pose).
    hand_action_scale: float = 0.15
    hand_action_clip_rad: float = 100.0
    # Low-pass on the executed action: a_f += alpha * (a - a_f); 1 executes the raw action.
    # At 50 Hz, 0.3 puts the -3 dB point near 2.9 Hz (simtoolreal_newton's lever against
    # a whole-body limit cycle the action-rate rewards alone did not break).
    action_filter_alpha: float = 1.0
    # MuJoCo does not enforce joint velocity limits: applied targets slew at the URDF limit.
    slew_targets_at_velocity_limit: bool = True

    # --- rewards: Gaussians exp(-mse / 2 sigma^2), averaged over the two Limbs --
    palm_keypoint_weight: float = 0.80
    palm_keypoint_std_m: float = 0.05
    hand_position_weight: float = 0.30
    hand_position_std_rad: float = 0.223607
    hand_velocity_weight: float = 0.12
    hand_velocity_std_rad_per_s: float = 1.0
    hand_action_rate_weight: float = 0.12
    hand_action_rate_std: float = 1.0
    arm_action_rate_weight: float = 0.20
    arm_action_rate_std: float = 1.0
    arm_joint_rate_weight: float = 0.05
    arm_joint_rate_std_rad: float = 0.02
    # Penalty on the commanded targets' RMS acceleration (vibration at the drives),
    # -weight * mean over arm/hand of min(acc / scale, clip); off by default. The
    # lift_cube_2 Reference's own RMS is 0.22 (arm) and 0.62 (hand) rad/s^2; a policy
    # chattering at 25 Hz reaches ~30 (arm) and ~300 (hand).
    target_acceleration_weight: float = 0.0
    arm_target_acceleration_scale: float = 10.0
    hand_target_acceleration_scale: float = 100.0
    target_acceleration_clip: float = 3.0

    # --- terminations: any Limb past a threshold for grace_steps steps ----------
    palm_keypoint_threshold_m: float = 0.08
    hand_position_threshold_rad: float = 1.35
    grace_steps: int = 5

    # --- Distillation (docs/adr/0005-recurrent-student-distilled-without-phase.md) -----------
    # False: the observations are the single group "policy", as always. True: two more groups,
    # "student" (the policy observations without the privileged inputs, student_observation_layout)
    # and "privileged" (those inputs: the Phase, and with grasp recovery the lost bits and the per-Hand
    # Phases); "policy" is unchanged, so the Teacher reads it as it was trained on.
    student_observations: bool = False

    # --- Task evaluation (scripts/evaluate.py --task) ----------------------------------------
    # None: the episode ends as in training. Not None: no tracking termination (palm, hand joints,
    # Object track, Hand loss, Recovery budget, Table), only a non-finite state; the episode times out
    # after this many steps instead of at the Reference's end (the evaluation judges the Object).
    task_episode_steps: int | None = None

    def student_observation_layout(self):
        """``(kept, privileged, binary)`` of this configuration (the module's student_observation_layout)."""
        object_name = None
        if self.stage >= 2:
            object_name = getattr(self, "object", None)
            if object_name is None:
                from bimanual_training.reference import reference_object

                object_name = reference_object(self.reference)
        return student_observation_layout(object_name, bool(getattr(self, "recovery_enabled", False)),
                                          bool(getattr(self, "rewind_enabled", False)),
                                          3 if getattr(self, "observe_placement", False) else 0,
                                          rewind_mode=getattr(self, "rewind_mode", "setdown"))

    def student_observation_space(self) -> int:
        """The size of the "student" observation group (228 for the basin with grasp recovery)."""
        return len(self.student_observation_layout()[0])

    def privileged_observation_space(self) -> int:
        """The size of the "privileged" observation group (5 for the basin with grasp recovery)."""
        return len(self.student_observation_layout()[1])


@configclass
class BimanualObjectImitationEnvCfg(BimanualMotionImitationEnvCfg):
    """Training stage 2, Fixed-object imitation: the Table and the Object (the
    Scene's cube or basin) are added, the Object starts where the Reference has it,
    and its pose is tracked too (simtoolreal_newton's object rewards and termination).

    The basin (55 colliders) stays within this contact budget: replay and random
    actions peak at 108 contacts and 165 constraint rows per world (2026-10-13).
    So does the book (4 boxes on 2 bodies): 11 contacts at rest, replay peaks at
    57 contacts and 46 rows, random actions at 15 and 33 (2026-10-13).
    basin_cube (the basin and the cube) does not: it raises nconmax to
    basin_cube_nconmax (below). The bags (13 or 15 colliders on 6 bodies, all on
    the Table) raise it to bag_nconmax: 33 contacts and 99 constraint rows per
    world at rest with the Limbs clear of it, random actions the same (2026-10-15);
    no Demonstration has measured a grasp yet.

    Observations: stage 1's 205, then per Limb the Object's centre and 6D
    orientation in the Hand-base frame (18), so a stage-1 policy can be expanded
    with zero weights (scripts/expand_checkpoint.py). An articulated Object (the
    book) appends its hinge angle and velocity (2) and per Limb the cover's
    fore-edge midpoint in the Hand-base frame (6): 231 in all
    (object_observation_space; the environment sets it from the Object). With
    basin_cube (the basin is the Object, the cube an extra free body) the cube's
    centre and 6D orientation in each Hand-base frame (18) come last: 241.
    The bag (bag, bag_sealed, bag_original) appends its 10 joints' angles and velocities (20)
    and per Limb its two short ends in the Hand-base frame (12): 255.
    Grasp recovery (recovery_enabled, basin only) appends, last, per Limb its own
    Grip point in its Hand-base frame, its lost bit and its own Phase (10): 233.
    The Step rewind (rewind_enabled, basin_cube only) appends, last, the Set-down bit (1): 242; in
    rewind_mode "reverse" the reversing and returning bits (2): 243.
    """

    stage: int = 2
    observation_space: int = 2 * OBSERVATIONS_PER_LIMB + 1 + 2 * OBJECT_OBSERVATIONS_PER_LIMB

    sim: SimulationCfg = SimulationCfg(
        dt=CONTROL_DT,
        render_interval=1,
        gravity=(0.0, 0.0, -9.81),
        physics=NewtonCfg(
            solver_cfg=MJWarpSolverCfg(
                # The Bases rest on the Table (persistent contacts) and the fingers grip
                # the Object: more contact and constraint room than stage 1.
                njmax=1000, nconmax=160, iterations=100, ls_iterations=50, solver="newton",
                integrator="implicitfast", cone="elliptic", impratio=10.0, use_mujoco_contacts=True,
            ),
            num_substeps=SUBSTEPS,
            use_cuda_graph=True,
        ),
    )

    # The Object (bimanual_dg5fs/scene.py OBJECTS): "cube", "basin", "book", "basin_cube", "bag",
    # "bag_sealed" or "bag_original". None takes the one the
    # Reference was demonstrated with (reference.reference_object); the environment writes the
    # resolved name back here, so a run's config.json names it.
    object: str | None = None
    # The Scene's Table and cube (bimanual_dg5fs/scene.py); MuJoCo's default friction. The
    # basin's geometry, mass and inertia come from the Scene (bimanual_training/basin.py), and so
    # do the book's, with its friction and hinge (bimanual_training/book.py; object_friction unused),
    # and the bag's, with its joints and soft contacts (bimanual_training/bag.py).
    object_size_m: float = scene.OBJECT_SIZE
    object_mass_kg: float = scene.OBJECT_MASS
    object_friction: float = 1.0
    table_friction: float = 1.0

    # --- Object tracking (simtoolreal_newton's weights and widths) --------------
    object_position_weight: float = 0.8
    object_position_std_m: float = 0.05
    object_orientation_weight: float = 0.4
    object_orientation_std_rad: float = 0.5
    # Episode ends when the Object is this far from the Reference for grace_steps.
    object_position_threshold_m: float = 0.12

    # --- an articulated Object's joints (the book's hinge, the bag's 10); unused for a rigid one ---
    # Gaussian of the joints' mean squared error against the Reference (their RMS error, squared).
    object_joint_weight: float = 0.6
    object_joint_std_rad: float = 0.25
    # Not None: the episode also ends when a joint is this far off for grace_steps.
    object_joint_threshold_rad: float | None = None
    # Observed: the joint position normalised to its range (-1 closed .. 1), the velocity times this.
    object_joint_velocity_scale: float = 0.2

    # --- the cube beside the basin (Object basin_cube); unused for the other Objects ---
    # Its tracking, as the Object's; its orientation error is taken over the cube's 24
    # symmetries (the one closest to the Reference's current orientation), since it may
    # land in the basin turned by 90 degrees.
    cube_position_weight: float = 0.8
    cube_position_std_m: float = 0.05
    cube_orientation_weight: float = 0.4
    cube_orientation_std_rad: float = 0.5
    # Episode ends when the cube is this far from the Reference for grace_steps.
    cube_position_threshold_m: float = 0.12
    # basin_cube's contact budget per world (replaces the solver's nconmax for this Object
    # only; njmax stays). MuJoCo-Warp counts its broadphase candidates against it too: a
    # 1-env replay peaks at 181 candidates and 131 contacts (cube in the basin, basin
    # lifted), random actions at 161 / 112, constraint rows at 174 (2026-10-14); 160
    # overflowed during the lift.
    basin_cube_nconmax: int = 256
    # The bags' contact budget per world (replaces the solver's nconmax for "bag", "bag_sealed" and "bag_original";
    # njmax stays): measured below.
    bag_nconmax: int = 256

    # --- grasp recovery (docs/adr/0003-recovery-per-hand-phase.md; basin only) -------------
    # Off, nothing below is used and the environment behaves as without it. On, each Hand has
    # its own Phase (CONTEXT.md: Hand loss, Forced release, Failure-state initialization,
    # Recovery, Re-entry frame) and the observations grow (RECOVERY_OBSERVATIONS_PER_LIMB).
    recovery_enabled: bool = False
    # Hand loss, per Hand, on geometry alone: the distance between the Hand's grip reference (a
    # fixed point in its Hand-base frame: where its Grip point sits on average while the Reference
    # lifts the Object) and its Grip point. Lost after lost_steps steps beyond lost_distance_m
    # while the Reference says the Hand holds; back after regained_steps steps within
    # regained_distance_m.
    recovery_lost_distance_m: float = 0.08
    recovery_lost_steps: int = 5
    recovery_regained_distance_m: float = 0.05
    recovery_regained_steps: int = 5
    # The frames a Hand holds the Object in the Reference; None: detected from the Reference
    # (the longest run of frames with the Hand more than half closed and its Grip point within
    # regained_distance_m of its grip reference), ending at the latest when the Object is back
    # down (the end of its lift, 2 cm above its start), so a release after that is no loss.
    recovery_left_hold_start_frame: int | None = None
    recovery_left_hold_end_frame: int | None = None
    recovery_right_hold_start_frame: int | None = None
    recovery_right_hold_end_frame: int | None = None
    # Training: a Forced release (and a Failure-state initialization) always ends in a loss of its
    # Hand when its override ends, and only a loss after one enters a Recovery; any other ends the
    # episode (hand_lost). Evaluation: any loss does.
    recovery_recover_any_loss: bool = False
    # A loss counts as following a Forced release within the release (and its retreat) and this
    # many steps after it; meanwhile the Object's track does not end the episode.
    recovery_loss_window_steps: int = 50
    # The Re-entry frame is searched in the lost Hand's approach, [0, its hold start); not None:
    # only in its last this many frames (basin_3's approaches last 404 and 624 frames, longer
    # than recovery_budget_steps, so an early Re-entry frame could not finish in time).
    recovery_reentry_window_frames: int | None = 150
    # The lost Hand's palm termination waits this many steps after the loss.
    recovery_grace_steps: int = 60
    # Both Phases resume when the lost Hand is back and the Object is within the usual thresholds
    # of the frozen frame: object_position_threshold_m, and its tilt from the frozen frame's under this.
    recovery_resume_tilt_rad: float = 0.5
    # The episode ends this many steps after the loss if the Phases have not resumed.
    recovery_budget_steps: int = 200
    # Not None: the Table is forbidden during a Recovery (from the loss until the resume): the
    # episode ends (table) when the basin's lowest point, its bottom rim (BASIN_BOTTOM_RADIUS about
    # the basin frame's origin, in its z = 0 plane) under its current tilt, is less than this far
    # above TABLE_TOP_Z, once the rim has been at least that high since the Forced release (or the
    # loss) began (a release near lift-off starts lower: basin_3's rim is 0.6 cm up at lift-off and
    # 3 cm from frame 710). None: the basin may be set down to regrasp (what the policies learned).
    recovery_table_clearance_m: float | None = None
    # Forced release: this fraction of the episodes starting before release_max_frame opens one
    # random Hand at a uniform frame of [release_min_frame, release_max_frame] for release_steps
    # steps (the Hand's open Home pose replaces its targets) and drives its Hand base away from
    # the basin at release_retreat_speed_m_s (horizontally, along the basin's x axis: +x for the
    # left Hand's bar, -x for the right's) and down at release_retreat_down_speed_m_s (the grasp
    # is a fingertip hook under the bar); the policy's arm actions for that Limb are ignored:
    # opening alone does not lose the bar, the two Hands squeeze the basin. None: from the
    # Object's lift-off to 50 frames before the Hands open, from the Reference.
    recovery_forced_release_probability: float = 0.2
    recovery_release_min_frame: int | None = None
    recovery_release_max_frame: int | None = None
    recovery_release_steps: int = 20
    recovery_release_retreat_speed_m_s: float = 0.25
    recovery_release_retreat_down_speed_m_s: float = 0.15
    # True: during the release the other Limb's arm action (its Hand-base twist) is zero too, so it
    # holds its arm targets and cannot push the basin after the retreating Hand (the policy
    # otherwise keeps the bar within reach of the open Hand); its finger actions stay the policy's.
    recovery_release_hold_other_arm: bool = False
    # Failure-state initialization: this fraction of the resets starts at a uniform lifted frame
    # (lift-off + 20 to 50 frames before the Hands open) with a Forced release of one random Hand at once.
    recovery_failure_start_probability: float = 0.15
    # Evaluation (scripts/evaluate.py --forced-release): not None, every episode has a Forced
    # release at this frame, of this Hand ("left" / "right"; None: a random one).
    recovery_forced_release_frame: int | None = None
    recovery_forced_release_hand: str | None = None

    # --- Step rewind (docs/adr/0004-step-rewind-reward-set-down.md; basin_cube only) ----------
    # Off, nothing below is used and the environment behaves as without it. On (CONTEXT.md: Step,
    # Step rewind, Set-down), the cube taken out of the basin and at rest on the Table starts a
    # Set-down, then the Phase returns to 0 with the Reference re-anchored (bimanual_training/rewind.py),
    # and the observations grow by the Set-down bit (REWIND_OBSERVATIONS).
    rewind_enabled: bool = False
    # Cube out: its centre, in the basin's frame, below the basin's bottom or outside its inner radius
    # at its height, for grace_steps steps, while the Reference has the cube in the basin: by default
    # the run of frames with the Reference's cube in the basin (inside its inner radius, below the rim)
    # that reaches the Reference's end; not None, from / to these frames instead.
    rewind_detect_start_frame: int | None = None
    rewind_detect_end_frame: int | None = None
    # The cube's release into the basin (where step 2's re-anchoring begins); None: the first frame of
    # the in-basin run after which the cube moves slower than rewind_rest_speed_m_s relative to the
    # basin for rewind_rest_steps frames.
    rewind_release_frame: int | None = None
    # At rest on the Table: its centre within rest_height_tolerance of a cube lying on the Table, slower
    # than rest_speed, for rest_steps consecutive steps.
    rewind_rest_steps: int = 5
    rewind_rest_height_tolerance_m: float = 0.01
    rewind_rest_speed_m_s: float = 0.05
    # The reachable box: +- this along x and y about the Reference's cube start. A cube at rest outside
    # it, or under the basin's first-frame footprint (within its rim radius), ends the episode (cube_lost).
    rewind_cube_box_m: float = 0.35
    # GR1 guard: in training only an environment-made removal can start a Step rewind; any other cube
    # out ends the episode (cube_lost). Evaluation: any cube out can.
    rewind_any_removal: bool = False
    # Failure-state initialization: this fraction of the training resets starts at a uniform lifted frame
    # (the basin's lift-off + 20 to its highest frame) with the cube on the Table: the Reference's cube
    # start plus a Gaussian offset (rewind_cube_offset_std_m per axis) inside the box and clear of the
    # basin and the Hands, a uniform yaw, flat, at rest.
    rewind_failure_start_probability: float = 0.15
    rewind_cube_offset_std_m: float = 0.10
    # Mid-episode removal: this fraction of the training episodes starting before the basin's lift-off
    # has its cube teleported onto the Table (as above, the basin left as it is) at a uniform lifted frame.
    rewind_removal_probability: float = 0.2
    # Set-down: the episode ends (setdown_timeout) after this many steps (also the longest wait for the
    # removed cube to come to rest, after which it is cube_lost).
    rewind_setdown_steps: int = 200
    # Exit: the basin within rewind_exit_object_m of its first-frame pose, its tilt from it under
    # rewind_exit_tilt_rad, slower than rewind_rest_speed_m_s, and both Hands' palm keypoints (RMS) within
    # rewind_exit_palm_m of their first-frame poses.
    rewind_exit_tilt_rad: float = 0.5
    rewind_exit_palm_m: float = 0.10
    # The exit's basin tolerance [m]; None: object_position_threshold_m (0.12 by default).
    rewind_exit_object_m: float | None = None
    # Staged exit (False: the single exit above). Stage A, "basin down and released": the basin within
    # rewind_exit_object_m and rewind_exit_tilt_rad of its first-frame pose, slower than
    # rewind_rest_speed_m_s, its origin within rewind_exit_height_m of its first-frame height, and both
    # Hands released: a Hand's hand-joint RMS error to the first frame under rewind_exit_hand_rad, or
    # every fingertip of it farther than rewind_exit_release_m from its grip bar. Stage B, "Hands home":
    # stage A's conditions still hold and both Hands' palm keypoints (RMS) within rewind_exit_palm_m;
    # the exit (Phase 0) follows stage B, the Set-down bit stays 1 until then.
    rewind_staged_exit: bool = False
    rewind_exit_height_m: float = 0.02
    rewind_exit_hand_rad: float = 0.4
    rewind_exit_release_m: float = 0.12
    # True: stage B from stage A's latch -- A reached at least once in this Set-down, the basin still
    # placed (as in A: rewind_exit_object_m, rewind_exit_tilt_rad, rest speed, rewind_exit_height_m), both
    # Hands' palm keypoints within rewind_exit_palm_m, and each Hand's mean fingertip distance to its grip
    # bar over rewind_exit_bar_clear_m; A's release (hand joints or every fingertip) need not still hold.
    rewind_exit_from_latch: bool = False
    rewind_exit_bar_clear_m: float = 0.09
    # Set-down rewards. The nominal Gaussians (palm keypoints, the basin's position and orientation) aim
    # at the first frame, 20-40 cm away when the Set-down starts, where their nominal widths are ~0 and
    # flat. Not None, these widths replace the nominal ones during a Set-down only (palm_keypoint_std_m,
    # object_position_std_m, object_orientation_std_rad).
    rewind_setdown_palm_std_m: float | None = None
    rewind_setdown_object_std_m: float | None = None
    rewind_setdown_object_orientation_std_rad: float | None = None
    # > 0: a dense Set-down term, weight * (1 - clip(d / rewind_setdown_progress_scale_m, 0, 1)), d the
    # mean of the basin's position error and both Hands' palm keypoint (RMS) errors to the first frame.
    rewind_setdown_progress_weight: float = 0.0
    rewind_setdown_progress_scale_m: float = 0.5
    # True: the progress distance d gets a fourth term, the Hands' mean hand-joint RMS error to the first
    # frame, rewind_setdown_progress_hand_scale_rad of it counting as rewind_setdown_progress_scale_m.
    rewind_setdown_progress_hand: bool = False
    rewind_setdown_progress_hand_scale_rad: float = 1.0
    # Not None: replaces hand_position_std_rad during a Set-down (the clenched Hands are ~0.7 rad RMS from
    # the open first frame, where the nominal Gaussian is ~0 and flat).
    rewind_setdown_hand_std_rad: float | None = None
    # > 0: a Set-down release term, weight * the Hands' mean of clip(mean fingertip distance to the Hand's
    # grip bar / rewind_exit_release_m, 0, 1): full once released.
    rewind_setdown_release_weight: float = 0.0
    # How the release term combines the Hands: "mean" (as above), or "min" (the Hand still on its bar
    # sets it). Gated: paid only while the basin is within rewind_exit_object_m (None:
    # object_position_threshold_m) of its first-frame position.
    rewind_setdown_release_reduce: str = "mean"
    rewind_setdown_release_gated: bool = False
    # The exit's "still" (stage A's placed basin, and the exits that test the basin down): the basin slower
    # than this [m/s].
    rewind_exit_still_m_s: float = 0.05
    # > 0: for this many frames after a Step-rewind exit (the Phase restarted at 0) the palm-keypoint and
    # hand-joint terminations are suspended (their counters held at 0; the Object and cube terminations
    # stay), and the Reference's hand-joint targets blend from the Hands' joints at the exit to the
    # Reference's over the same frames (as the palm targets' approach weight does).
    rewind_exit_grace_frames: int = 0
    # One-time rewards: + rewind_exit_bonus on the step the exit fires (with the staged exit: stage B),
    # - rewind_timeout_penalty on the step the Set-down times out (setdown_timeout).
    rewind_exit_bonus: float = 0.0
    rewind_timeout_penalty: float = 0.0
    # One-time reward on the step stage A latches (staged exit; once per Set-down).
    rewind_stage_a_bonus: float = 0.0
    # After the exit the Hands' and the cube's tracks are re-anchored to the cube (from the grasp to the
    # cube's lift-off in the Reference) and to the basin (from the cube's release). True: the cube's anchor
    # ramps in from none at frame 0 (where the exit left the Hands) to the grasp, and the two anchors
    # blend over the carry; False: the cube's anchor from frame 0 to the release, the basin's after it
    # (the targets then jump at the exit and at the release).
    rewind_blend_anchors: bool = True
    # Evaluation (scripts/evaluate.py --cube-removal): not None, every episode's cube is teleported onto
    # the Table at this frame (training perturbations off with a fixed start frame).
    rewind_removal_frame: int | None = None
    # Restart initialization (CONTEXT.md; docs/adr/0006, its last section; either rewind_mode): the episode
    # starts as a Step rewind's exit leaves one -- Phase 0, the Limbs and the basin at the first frame, the
    # cube teleported onto the Table as a removal teleports it (rewind_cube_offset_std_m, rewind_cube_box_m,
    # clear of the basin and the Hand bases, uniform yaw, at rest), the Reference re-anchored to it as after
    # an exit (the basin's anchor its first frame), the bits 0, rewind_exit_grace_frames applying as after an
    # exit; as in a post-exit episode no further removal (a cube out ends it). How the training resets are
    # shared (rsi_start_index None), in this order: (1) Reference state initialization draws the frame, 0
    # with probability rsi_start_probability, else uniform in [0, last frame); (2) a Failure-state
    # initialization replaces it with probability rewind_failure_start_probability, whatever (1) drew; (3) of
    # the resets left at frame 0 (and not (2)), rewind_restart_start_fraction become Restart
    # initializations. Of all training resets: Failure-state p_f, Restart (1 - p_f) * (p_rsi + (1 - p_rsi) /
    # last frame) * p_r, ~(1 - p_f) * p_rsi * p_r (0.2 * 0.85 * 0.5 = 8.5% with p_r 0.5). 0: off.
    rewind_restart_start_fraction: float = 0.0
    # Evaluation (scripts/evaluate.py --restart-start): True, every episode (bar Failure-state
    # initializations, off in evaluation) begins with a Restart initialization, at frame 0.
    rewind_restart_start: bool = False
    # The Restart initialization's exit state (docs/adr/0006, "Exit state"): a real Return-home exit leaves
    # the Hands up to rewind_home_palm_m / rewind_home_hand_rad off the first frame, moving, with their
    # targets where the Return home left them; a Restart initialization starts exactly at the first frame,
    # at rest. > 0: a Restart initialization perturbs each arm joint (rewind_restart_arm_noise_rad) and each
    # hand joint (rewind_restart_hand_noise_rad) of both Limbs by a Gaussian of that std, clipped to the
    # joint limits, sets every joint velocity to a Gaussian of std rewind_restart_joint_velocity_std [rad/s]
    # (0: at rest; any of the three > 0 also drops the Reference's frame-0 velocities, which have a
    # 10.5 rad/s transient in a right-hand joint), and starts the drive targets, the previous targets, the
    # hand actions and the exit's hand-joint blend (rewind_exit_grace_frames) at the perturbed joints, as a
    # reset starts them at the Reference's. Arm noise 0.05 rad moves the palm keypoints (RMS, the larger
    # of the two Hands) off the first frame by 6.6 cm on average (median 6.3, 95th percentile 11.2), at most
    # 17.6 cm (200 Restart initializations, 16 envs); a real exit leaves them under rewind_home_palm_m.
    # All three 0 (default): the Restart initialization as before, bit for bit.
    rewind_restart_arm_noise_rad: float = 0.0
    rewind_restart_hand_noise_rad: float = 0.0
    rewind_restart_joint_velocity_std: float = 0.0
    # How the Step rewind brings the Hands back (docs/adr/0006-step-rewind-reversed-phase.md): "setdown"
    # (ADR 0004: the reward-guided Set-down above, one observed bit) or "reverse" (a Reversal then a
    # Return home, below, two observed bits). In "reverse" the Set-down's own settings (rewind_setdown_*
    # rewards and widths, the staged exit, rewind_exit_* except rewind_exit_grace_frames, the bonuses and
    # the timeout penalty) are not used; the removal, the rest, the box, the GR1 guard and the
    # re-anchoring after the exit are shared.
    rewind_mode: str = "setdown"
    # Reversal: once the removed cube is at rest the Phase runs backward by rewind_reverse_speed frames
    # per step down to the stop frame; the targets are the Reference's own frames (velocities negated and
    # scaled by the speed), the cube untracked, the nominal rewards and terminations. The stop frame (None:
    # derived from the Reference) is the first frame of the approach to the basin's handles (the run of
    # frames, holding the basin's lift-off, in which a Hand's Grip point is within
    # rewind_reverse_grip_distance_m of its grip reference, recovery.py's measure; the earlier Hand's),
    # less rewind_reverse_stop_margin_frames.
    rewind_reverse_speed: int = 2
    rewind_reverse_stop_frame: int | None = None
    rewind_reverse_stop_margin_frames: int = 50
    rewind_reverse_grip_distance_m: float = 0.08
    # Return home: the Reference suspended, the palm keypoint and hand joint Gaussians aim at the first
    # frame with these widths, plus weight * (1 - clip(d / rewind_home_progress_scale_m, 0, 1)), d the mean
    # of both Hands' palm keypoint RMS errors to the first frame and the Hands' mean hand-joint RMS error
    # times rewind_home_hand_scale_m_per_rad; no Object or cube term; the palm, hand-joint and Object
    # terminations off (cube_lost stays). Exit (Phase 0, re-anchored as after a Set-down) with both Hands'
    # palm keypoints within rewind_home_palm_m and both Hands' hand-joint RMS errors within
    # rewind_home_hand_rad of the first frame; after rewind_home_steps steps without it the episode ends
    # (home_timeout, no penalty).
    rewind_home_palm_std_m: float = 0.20
    rewind_home_hand_std_rad: float = 0.7
    rewind_home_progress_weight: float = 1.0
    rewind_home_progress_scale_m: float = 0.5
    rewind_home_hand_scale_m_per_rad: float = 0.5
    rewind_home_palm_m: float = 0.10
    rewind_home_hand_rad: float = 0.4
    rewind_home_steps: int = 150
    # Not None: the Return home's exit also needs both Hands' palm speed under this [m/s] (the RMS over the
    # palm keypoints of their displacement since the previous step, divided by the step). The budget stays
    # rewind_home_steps (home_timeout). None (default): the exit as before, whatever the Hands' speed.
    rewind_home_still_m_s: float | None = None


@configclass
class BimanualPlacementImitationEnvCfg(BimanualObjectImitationEnvCfg):
    """Training stage 3, Generalised imitation: stage 2 with the Object placed
    anywhere a Transform bank covers (scripts/build_transform_bank.py), the whole
    Reference moved with it, and the cube's 24 symmetries (Object symmetry) taken
    as the one closest to the Reference's current orientation. Observations and
    rewards keep stage 2's layout and weights."""

    stage: int = 3
    bank: str = "lift_cube_2_box"
    # Mix of placements per episode (simtoolreal_newton's anchored list): this share
    # on the Demonstration's own placement (bank entry 0), the near band (within
    # the distance and yaw below) weighted near_band_weight, the rest uniform.
    demo_share: float = 0.125
    near_band_m: float = 0.05
    near_band_deg: float = 15.0
    near_band_weight: float = 2.0
    # Not None: every episode uses this bank entry (evaluation).
    placement_index: int | None = None
    # The policy also observes the episode's placement (x, y [m], folded yaw [rad]),
    # appended after stage 2's observations: once the Object is in the Hands, nothing
    # else tells which placement the Reference was moved to.
    observe_placement: bool = False
    # The policy works in the placement's frame: it observes the Hand-base poses
    # moved back by the inverse placement and its twist actions are rotated by the
    # placement's yaw; the Arms' joints are observed as their deviation from the
    # moved Reference added to the Demonstration's. A Reference followed exactly
    # then looks (and is commanded) as the Demonstration's own.
    canonical_frame: bool = False
