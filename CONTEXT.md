# Bimanual DG-5F-S

A twin of Nando's bimanual teleoperation setup in which each UR5e arm carries a Tesollo DG-5F-S hand, built for teleoperation and policy training.

## Language

### Setups

**Reference setup**:
Nando's original bimanual rig and its repo (`robohand-master_wsl3`): two UR5e arms with placeholder end-effectors, driven by cube tracking and Manus gloves.
_Avoid_: original repo, Nando's repo

**Twin**:
This project: a clean sibling of the Reference setup that keeps its layout, arm placement and conventions, but mounts a Hand on each Arm.
_Avoid_: copy, fork, clone

### Robot

**Side**:
Which half of the bimanual rig something belongs to, left or right, as seen by the operator of this Twin (opposite to the Reference setup's viewpoint, so the Reference "left" Arm is our right one); an Arm and the Hand mounted on it always share a Side.
_Avoid_: ur5_1 / ur5_2 and the Reference's left/right labels

**Arm**:
One UR5e manipulator, identified by its Side.
_Avoid_: robot, UR

**Hand**:
One 20-DOF Tesollo DG-5F-S dexterous hand, left- or right-handed to match its Side.
_Avoid_: gripper, end-effector, DG5F (that is the larger model), 15-DOF variant

**Mount**:
Tesollo's adapter that fixes a Hand to its Arm's tool flange.
_Avoid_: adapter plate, flange plate

**Mount yaw**:
The rotation of a Hand about its Arm's tool axis; set per Side and still to be measured on the real rig.

**Limb**:
One Arm with its Hand fixed on it by the Mount, for one Side; the unit that is modelled, simulated and commanded as a whole.
_Avoid_: robot, arm unit, arm (when the Hand is included)

**Base pose**:
The world pose of an Arm's base: the Reference setup's calibrated poses, made mirror-symmetric between the two Sides.

**Home pose**:
The joint configuration both Limbs start from: for the right Arm, the Reference setup's default teleop home with the wrist turned so the Hand points forward, thumb up, instead of at the other Hand; the left Limb is its mirror image; both Hands fully open.
_Avoid_: rest pose, default pose, initial pose

### Teleoperation

**Operator**:
The person teleoperating, standing behind the Arm bases and facing the way the Hands point; Sides are named from the Operator's point of view.

**Glove**:
One MANUS glove worn by the Operator; it supplies the finger angles for the Hand of the same Side.
_Avoid_: manus (unqualified)

**Wrist board**:
The small AprilTag cube strapped to a Glove's wrist (right: tags 0, 2, 4; left: tags 1, 3, 5), whose tracked pose gives the Operator's wrist pose.
_Avoid_: tracking cube (the Reference setup's hand-held input device), hand board

**World board**:
The ChArUco board that defines the tracking world frame in which the overhead camera reports Wrist board poses.
_Avoid_: charuco (unqualified), calibration board

**Wrist calibration**:
The fixed transform from a Wrist board to the Operator's wrist on that Glove.
_Avoid_: board offset, tracking origin offset

**Neutral pose**:
The Operator's wrist pose captured when a Limb is engaged, paired with the robot's Home pose; afterwards the Limb moves away from Home by how far the wrist has moved from it.
_Avoid_: initial pose, zero pose, home (that is the robot's Home pose)

**Clutch**:
Disengaging a Limb so it holds still; re-engaging sends it back to the Home pose and captures a new Neutral pose.
_Avoid_: pause (unqualified), freeze

**Finger retargeting**:
Turning a Glove's finger angles into Hand joint targets with Tesollo's per-joint formula.
_Avoid_: hand IK, finger mapping

**Demonstration**:
One recorded teleoperation episode in the Scene, saved only when recording is requested.
_Avoid_: recording, trajectory, log

### Simulation

**Scene**:
The simulated world containing both Limbs at their Base poses, the Table and the Object; it can be loaded, rendered and moved, but defines no task.
_Avoid_: environment, env, world

**Table**:
The work surface the Limbs act on in the Scene.

**Object**:
A free body in the Scene that the Hands manipulate, chosen per run: a 15 cm cube (default), a basin with two handles, to be lifted by its handles, a hardcover book, to be opened, the basin with a cube beside it, to put the cube in the basin and lift both, or a coffee bag (an industrial 2.5 kg bag of coffee, 35 × 22 × 10 cm, lying flat; in three variants: with flat sealed seams at its short ends, without them and with the underside of its ends raised for a finger to slide under, or without either), to be lifted by its short ends so that it sags in the middle (it is articulated too: rigid segments along its length joined by sprung joints, standing in for a soft body); the book is articulated (its front cover turns on a hinge along the spine), and with the cube the basin is the Object and the cube an extra free body recorded alongside it. In teleoperation only, the coffee bag can also be the Flex bag.
_Avoid_: cube (unqualified), box

**Flex bag**:
The coffee bag as a true soft body (`bag_flex`), **for teleoperation only**: a MuJoCo flex with the bag's size and mass, a grid of point masses split into tetrahedra whose edges are held by soft, critically damped constraints, so that lifted by one short end it bends without hanging down. The training stack cannot simulate it, so no Reference, Task environment or policy uses it. It has no rigid body or joints: it is recorded by its vertex positions, and its pose is their centroid with the rotation that best fits its rest shape.
_Avoid_: soft bag (unqualified), deformable bag, bag (unqualified: that is the articulated one)

**Task environment**:
A training environment built on top of the Scene that adds observations, actions, resets and rewards for one task.
_Avoid_: environment (unqualified), env

### Training

**Reference**:
The per-frame targets derived from one Demonstration (Hand-base poses and Hand joints of both Limbs, and the Object pose, with the joint angles of an articulated Object such as the book's cover) that a policy learns to imitate.
_Avoid_: target trajectory, expert data, demo (unqualified)

**Phase**:
How far into the Reference an episode is, from 0 at its first frame to 1 at its last; the only part of the Reference the policy observes. It advances one frame per step except during a Recovery, when it is frozen for the holding Hand and rewound for the lost one.
_Avoid_: progress, time index

**Reference state initialization**:
Starting a training episode at a random frame of the Reference, with the Limbs (and the Object) placed as in that frame.
_Avoid_: random start, RSI (unexpanded)

**Training stage**:
One of three successive versions of the imitation task: Motion imitation (the Limbs reproduce the Reference without the Object), Fixed-object imitation (the Object starts exactly as in the Demonstration) and Generalised imitation (the Object starts anywhere a Transform bank covers).
_Avoid_: curriculum level, phase (that is the Phase)

**Transform bank**:
A dense set of feasible Object placements inside the training box, each with the Reference retargeted to it (both Arms re-solved by inverse kinematics in the Demonstration's joint family, the Hands unchanged), used to generalise one Demonstration to Generalised imitation.

**Object placement**:
Where the Object starts on the Table, as a planar move of the Demonstration's start pose: a translation along the Table and a yaw about the vertical axis through the Object's centre, the yaw folded into [-45°, +45°] because the cube looks the same every 90°. The whole Reference moves rigidly with it.
_Avoid_: transform (unqualified), randomization, object pose

**Object symmetry**:
One of the 24 rotations that leave the cube unchanged. At every step the Object's orientation is taken as the symmetry-equivalent one closest to the Reference's current orientation, wherever it is used (rewards, observations, the Object frame of the Hand rewards); so is the orientation of the cube beside the basin.
_Avoid_: canonical orientation, flip

**Feasibility map**:
For a regular grid of Object placements, whether the retargeted Reference can be executed: inverse kinematics converges, every joint stays clear of its limits and under its speed limit, and no Limb touches the other Limb or the Table. Each placement records the first criterion it fails.
_Avoid_: reachability map, workspace (unqualified)

**Grip point**:
Where on the Object a Hand holds it (the fore-edge of the book's cover, the two short ends of the bag, each handle of the basin), expressed in the Object's frame so that it moves with the Object.
_Avoid_: handle (unqualified), contact point, anchor

**Hand loss**:
A Hand's Grip point being out of its reach for several consecutive steps while the Reference says it holds the Object, judged on geometry alone (no contact sensing); the Hand is back once the Grip point stays within reach for several steps. Judged per Hand, so one Hand can lose the basin while the other still holds it.
_Avoid_: drop (that is the Object leaving every Hand), slip, release (that is deliberate)

**Forced release**:
A training perturbation in which the environment opens one Hand for a short while, at a random time while the Object is held, so that a Hand loss happens that the policy did not choose.
_Avoid_: impulse, push, disturbance (unqualified)

**Failure-state initialization**:
Starting a training episode in a failed state, such as one Hand holding the basin while the other has lost it, or the basin back on the Table with both Hands lifted, so that recovery is practised from its first step; the counterpart of Reference state initialization.
_Avoid_: post-drop start, recovery reset

**Recovery**:
What follows a Hand loss while the Object is held: the holding Hand's Phase freezes and its target becomes keeping its own Grip point where it was, while the lost Hand's Phase rewinds to its Re-entry frame and replays its approach aimed at its Grip point where it now is; both Phases resume together once the lost Hand is back and the Object is again within the usual thresholds of the frozen frame, or the episode ends when the Recovery budget runs out. In training a Recovery only follows a Forced release or a Failure-state initialization; a Hand loss the policy caused ends the episode.
_Avoid_: realignment (simtoolreal's name for the full-drop case), rollback, regrasp mode

**Re-entry frame**:
The frame of a Hand's approach whose palm pose, seen from the Object, is nearest the Hand's current pose; where that Hand's Phase restarts in a Recovery.
_Avoid_: rollback frame, nearest frame

**Step**:
A sub-task of a Reference delimited by a state of the Objects: in the basin-and-cube Demonstration, step 1 puts the cube into the basin and step 2 lifts the basin.
_Avoid_: stage (that is the Training stage), segment, subtask (unexpanded)

**Step rewind**:
What follows the cube being taken out of the lifted basin by the environment and coming to rest on the Table: a Reversal, then a Return home, then the Phase restarts at 0 and the Reference is imitated again from its first frame, step 1 aimed at the cube where it now rests and step 2 at the basin where it was placed. It keeps one Phase for both Hands. A cube the policy itself lets out of the basin ends the episode; in training a Step rewind follows only an environment-made removal (a Failure-state initialization or a mid-episode removal).
_Avoid_: recovery (that is the Hand-loss case), rollback, restart (unqualified)

**Restart initialization**:
Starting a training episode in the state a Step rewind leaves when the Phase restarts at 0: the Limbs and the basin as at the first frame, the cube put on the Table away from where the Demonstration has it, and the Reference aimed at the cube where it lies; the episode then goes on as one after a Step rewind, so that the displaced cube grasp is practised without first going through a removal, a Reversal and a Return home.
_Avoid_: restart (unqualified), rewind start, displaced start

**Reversal**:
The first part of a Step rewind: the Phase runs backward through the Reference, at twice the Demonstration's speed, from the frame of the removal to just before the basin grasp, so that the policy imitates the lift and the basin grasp in reverse (basin placed, handles released) with the ordinary imitation rewards; the cube is ignored. Losing the reversed Reference ends the episode as losing the forward one does.
_Avoid_: backward playback, set-down (the old reward-guided mechanism), undo

**Return home**:
The second part of a Step rewind: with the Reference suspended and no Object term, the policy is rewarded for bringing both Hands to their first-frame poses with open fingers, within a fixed time, after which the Phase restarts at 0; running out of time ends the episode.
_Avoid_: homing, reset (that is the environment's), set-down

**Teacher**:
A policy trained with the Phase and the recovery state (lost bits, per-Hand Phases) in its observation: information the environment computes and a robot cannot sense.
_Avoid_: expert, privileged policy (unexpanded), oracle

**Student**:
A policy that observes only what the robot can sense (both Limbs' joints, targets, palms and fingertips, the Object's pose and Grip points in the Hand-base frames) and keeps a memory of the episode in a recurrent state, from which it must infer where it is in the task and whether a Hand has lost its grip.
_Avoid_: deployable policy, blind policy

**Distillation**:
Training a Student to reproduce a Teacher's actions: the Student drives the environment, the Teacher labels every visited state with its own mean action, and the Student is fitted to those labels (DAgger); optionally the Student's memory is also trained to reconstruct the Teacher's privileged inputs (Phase, lost bits).
_Avoid_: behaviour cloning (that is the offline variant), imitation (that is what the Teacher does with the Reference)

**Task evaluation**:
Judging a policy by what happened to the Object and when, not by frame-by-frame agreement with the Reference: the basin grasped by both Hands, lifted high enough for long enough, set down near the Reference's final pose within a time budget, and after a Forced release re-grasped and lifted again; the resemblance to the Reference is reported separately, after dynamic time warping, as information.
_Avoid_: time-aligned evaluation (that is the Teacher's), success rate (unqualified)
