from pathlib import Path
import math

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg
from isaaclab.actuators import ImplicitActuatorCfg


# =========================================
# =============== Joint ===================
# =========================================

# Legs (12 DoF)
# left_hip_pitch_joint, left_hip_roll_joint, left_hip_yaw_joint
# left_knee_joint, left_ankle_pitch_joint, left_ankle_roll_joint
# right_hip_pitch_joint, right_hip_roll_joint, right_hip_yaw_joint
# right_knee_joint, right_ankle_pitch_joint, right_ankle_roll_joint

# Waist (1 DoF)
# waist_yaw_joint

# Arms (10 DoF)
# left_shoulder_pitch_joint, left_shoulder_roll_joint
# left_shoulder_yaw_joint, left_elbow_joint, left_wrist_roll_joint
# right_shoulder_pitch_joint, right_shoulder_roll_joint
# right_shoulder_yaw_joint, right_elbow_joint, right_wrist_roll_joint


# -----------------------------------------------------------------------------
# Asset paths
# -----------------------------------------------------------------------------

_CURRENT_DIR = Path(__file__).resolve().parent

G1_ASSET = {
    "urdf_path": str(_CURRENT_DIR / "urdf" / "G1_23dof.urdf"),
    "usd_path": str(_CURRENT_DIR / "usd" / "G1_23dof.usd"),
    "usd_dir": str(_CURRENT_DIR / "usd"),
    "usd_filename": "G1_23dof.usd",
}

Path(G1_ASSET["usd_dir"]).mkdir(parents=True, exist_ok=True)


# -----------------------------------------------------------------------------
# URDF -> USD conversion
# -----------------------------------------------------------------------------

urdf_cfg = sim_utils.UrdfConverterCfg(
    asset_path=G1_ASSET["urdf_path"],
    usd_dir=G1_ASSET["usd_dir"],
    usd_file_name=G1_ASSET["usd_filename"],
    fix_base=False,
    merge_fixed_joints=True,
    make_instanceable=True,
    force_usd_conversion=True,
    collision_from_visuals=False,
    self_collision=False,
    joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
        drive_type="force",
        target_type="position",
        gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(
            stiffness=0.0,
            damping=0.0,
        ),
    ),
)

urdf_converter = sim_utils.UrdfConverter(cfg=urdf_cfg)


# -----------------------------------------------------------------------------
# Conversion check
# -----------------------------------------------------------------------------

converted_usd_path = Path(urdf_converter.usd_path).resolve()
expected_usd_path = Path(G1_ASSET["usd_path"]).resolve()

if not converted_usd_path.is_file():
    raise RuntimeError(
        f"G1 URDF -> USD conversion failed.\n"
        f"Expected USD file: {converted_usd_path}"
    )

if converted_usd_path == expected_usd_path:
    print(f"[G1] URDF conversion success: {converted_usd_path}")
else:
    print(
        "[G1] URDF conversion succeeded, but output path differs.\n"
        f"  converted: {converted_usd_path}\n"
        f"  expected : {expected_usd_path}"
    )


# -----------------------------------------------------------------------------
# Motor reflected inertia
# -----------------------------------------------------------------------------

ARMATURE_5020 = 0.003609725
ARMATURE_7520_14 = 0.010177520
ARMATURE_7520_22 = 0.025101925

# Parallel ankle mechanism
ARMATURE_ANKLE = 2.0 * ARMATURE_5020

# -----------------------------------------------------------------------------
# PD gain design
# -----------------------------------------------------------------------------

NATURAL_FREQ = 10.0 * 2.0 * math.pi
DAMPING_RATIO = 2.0

STIFFNESS_5020 = ARMATURE_5020 * NATURAL_FREQ**2
STIFFNESS_7520_14 = ARMATURE_7520_14 * NATURAL_FREQ**2
STIFFNESS_7520_22 = ARMATURE_7520_22 * NATURAL_FREQ**2
STIFFNESS_ANKLE = ARMATURE_ANKLE * NATURAL_FREQ**2

DAMPING_5020 = (
    2.0 * DAMPING_RATIO * ARMATURE_5020 * NATURAL_FREQ
)
DAMPING_7520_14 = (
    2.0 * DAMPING_RATIO * ARMATURE_7520_14 * NATURAL_FREQ
)
DAMPING_7520_22 = (
    2.0 * DAMPING_RATIO * ARMATURE_7520_22 * NATURAL_FREQ
)
DAMPING_ANKLE = (
    2.0 * DAMPING_RATIO * ARMATURE_ANKLE * NATURAL_FREQ
)


# -----------------------------------------------------------------------------
# G1 Articulation Configuration
# -----------------------------------------------------------------------------

G1_CFG: ArticulationCfg = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",

    spawn=sim_utils.UsdFileCfg(
        usd_path=str(converted_usd_path),

        activate_contact_sensors=True,

        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),

        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            fix_root_link=False,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=4,
        ),
    ),

    # -------------------------------------------------------------------------
    # Initial state
    # -------------------------------------------------------------------------
    init_state=ArticulationCfg.InitialStateCfg(
        # Spawn height
        pos=(0.0, 0.0, 0.78),

        joint_pos={
            # -----------------------------------------------------------------
            # Legs
            # -----------------------------------------------------------------
            ".*_hip_yaw_joint": 0.0,
            ".*_hip_roll_joint": 0.0,
            ".*_hip_pitch_joint": -0.0873,
            ".*_knee_joint": 0.3491,
            ".*_ankle_pitch_joint": -0.2618,
            ".*_ankle_roll_joint": 0.0,

            # -----------------------------------------------------------------
            # Waist
            # -----------------------------------------------------------------
            "waist_yaw_joint": 0.0,

            # -----------------------------------------------------------------
            # Arms
            # -----------------------------------------------------------------
            "left_shoulder_pitch_joint": 0.0,
            "right_shoulder_pitch_joint": 0.0,
            "left_shoulder_roll_joint": 0.2182,
            "right_shoulder_roll_joint": -0.2182,
            ".*_shoulder_yaw_joint": 0.0,
            ".*_elbow_joint": 1.309,
            ".*_wrist_roll_joint": 0.0,
        },

        joint_vel={
            ".*": 0.0,
        },
    ),

    soft_joint_pos_limit_factor=0.9,

    actuators={
        # -------------------------------------------------------------------------
        # Legs: hip + knee (8 DoF)
        # -------------------------------------------------------------------------

        # Mode 10
        # "legs": ImplicitActuatorCfg(
        #     joint_names_expr=[
        #         ".*_hip_yaw_joint",
        #         ".*_hip_roll_joint",
        #         ".*_hip_pitch_joint",
        #         ".*_knee_joint",
        #     ],

        #     effort_limit_sim={
        #         ".*_hip_yaw_joint": 88.0,
        #         ".*_hip_roll_joint": 139.0,
        #         ".*_hip_pitch_joint": 139.0,
        #         ".*_knee_joint": 139.0,
        #     },

        #     velocity_limit_sim={
        #         ".*_hip_yaw_joint": 32.0,
        #         ".*_hip_roll_joint": 20.0,
        #         ".*_hip_pitch_joint": 20.0,
        #         ".*_knee_joint": 20.0,
        #     },

        #     stiffness={
        #         ".*_hip_yaw_joint": STIFFNESS_7520_14,
        #         ".*_hip_roll_joint": STIFFNESS_7520_22,
        #         ".*_hip_pitch_joint": STIFFNESS_7520_22,
        #         ".*_knee_joint": STIFFNESS_7520_22,
        #     },

        #     damping={
        #         ".*_hip_yaw_joint": DAMPING_7520_14,
        #         ".*_hip_roll_joint": DAMPING_7520_22,
        #         ".*_hip_pitch_joint": DAMPING_7520_22,
        #         ".*_knee_joint": DAMPING_7520_22,
        #     },

        #     armature={
        #         ".*_hip_yaw_joint": ARMATURE_7520_14,
        #         ".*_hip_roll_joint": ARMATURE_7520_22,
        #         ".*_hip_pitch_joint": ARMATURE_7520_22,
        #         ".*_knee_joint": ARMATURE_7520_22,
        #     },
        # ),

        # Mode 4
        "legs": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_hip_yaw_joint",
                ".*_hip_roll_joint",
                ".*_hip_pitch_joint",
                ".*_knee_joint",
            ],

            effort_limit_sim={
                ".*_hip_yaw_joint": 88.0,
                ".*_hip_roll_joint": 139.0,
                ".*_hip_pitch_joint": 88.0,
                ".*_knee_joint": 139.0,
            },

            velocity_limit_sim={
                ".*_hip_yaw_joint": 32.0,
                ".*_hip_roll_joint": 20.0,
                ".*_hip_pitch_joint": 32.0,
                ".*_knee_joint": 20.0,
            },

            stiffness={
                ".*_hip_yaw_joint": STIFFNESS_7520_14,
                ".*_hip_roll_joint": STIFFNESS_7520_22,
                ".*_hip_pitch_joint": STIFFNESS_7520_14,
                ".*_knee_joint": STIFFNESS_7520_22,
            },

            damping={
                ".*_hip_yaw_joint": DAMPING_7520_14,
                ".*_hip_roll_joint": DAMPING_7520_22,
                ".*_hip_pitch_joint": DAMPING_7520_14,
                ".*_knee_joint": DAMPING_7520_22,
            },

            armature={
                ".*_hip_yaw_joint": ARMATURE_7520_14,
                ".*_hip_roll_joint": ARMATURE_7520_22,
                ".*_hip_pitch_joint": ARMATURE_7520_14,
                ".*_knee_joint": ARMATURE_7520_22,
            },
        ),

        # -------------------------------------------------------------------------
        # Ankles: parallel mechanism (4 DoF)
        # -------------------------------------------------------------------------
        "feet": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_ankle_pitch_joint",
                ".*_ankle_roll_joint",
            ],

            effort_limit_sim=35.0,
            velocity_limit_sim=30.0,

            stiffness=STIFFNESS_ANKLE,
            damping=DAMPING_ANKLE,
            armature=ARMATURE_ANKLE,
        ),

        # -------------------------------------------------------------------------
        # Waist: yaw only (1 DoF)
        # -------------------------------------------------------------------------
        "waist": ImplicitActuatorCfg(
            joint_names_expr=[
                "waist_yaw_joint",
            ],

            effort_limit_sim=88.0,
            velocity_limit_sim=32.0,

            stiffness=STIFFNESS_7520_14,
            damping=DAMPING_7520_14,
            armature=ARMATURE_7520_14,
        ),

        # -------------------------------------------------------------------------
        # Arms: shoulder + elbow + wrist roll (10 DoF)
        # -------------------------------------------------------------------------
        "arms": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_shoulder_pitch_joint",
                ".*_shoulder_roll_joint",
                ".*_shoulder_yaw_joint",
                ".*_elbow_joint",
                ".*_wrist_roll_joint",
            ],

            effort_limit_sim=25.0,
            velocity_limit_sim=37.0,

            stiffness=STIFFNESS_5020,
            damping=DAMPING_5020,
            armature=ARMATURE_5020,
        ),
    },
)