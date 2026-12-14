from __future__ import annotations

from abc import abstractmethod

import torch

from isaaclab.assets import Articulation
from isaaclab.sensors import ContactSensor

from lib.env.env import Env

from .G1_base_env_cfg import G1BaseEnvCfg


class G1BaseEnv(Env):

    # Load config file
    cfg: G1BaseEnvCfg

    def __init__(self, cfg: G1BaseEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        # Environment IDs
        self.total_env_ids = torch.arange(self.num_envs, device=self.device)

        # Joint Limits
        self.joint_pos_limits = self._robot.data.joint_pos_limits
        self.joint_vel_limits = self._robot.data.joint_vel_limits
        self.soft_joint_torque_limits = self.cfg.soft_torque_limit * self._robot.data.joint_effort_limits

        # All actuated joints (23 DoF)
        self._joint_dof_ids, self._joint_dof_names = self._robot.find_joints(".*")

        # Leg joints (12 DoF)
        self.total_leg_joint_ids, self.total_leg_joint_names = self._robot.find_joints(
            [
                r".*_hip_(pitch|roll|yaw)_joint",
                r".*_knee_joint",
                r".*_ankle_(pitch|roll)_joint",
            ]
        )

        # Upper-body joints (11 DoF)
        self.total_arm_joint_ids, _ = self._robot.find_joints(
            [
                r"waist_yaw_joint",
                r".*_shoulder_(pitch|roll|yaw)_joint",
                r".*_elbow_joint",
                r".*_wrist_roll_joint",
            ]
        )

        # Specific joint groups

        # Regularized upper-body joints (3 DoF)
        self.deviation_arm_joint_ids, _ = self._robot.find_joints(
            [
                r"waist_yaw_joint",
                r".*_wrist_roll_joint",
            ]
        )

        # Swing arm joints (8 DoF)
        self.swing_arm_joint_ids, _ = self._robot.find_joints(
            [
                r".*_shoulder_(roll|pitch|yaw)_joint",
                r".*_elbow_joint",
            ]
        )

        # Hip yaw / roll
        self.hip_xz_joint_ids, _ = self._robot.find_joints(
            [
                r".*_hip_yaw_joint",
                r".*_hip_roll_joint",
            ]
        )

        # Knee
        self.knee_joint_ids, _ = self._robot.find_joints(r".*_knee_joint")

        # Ankle pitch / roll
        self.ankle_xy_joint_ids, _ = self._robot.find_joints(
            [
                r".*_ankle_pitch_joint",
                r".*_ankle_roll_joint",
            ]
        )

        # Waist joint
        self.torso_joint_ids, _ = self._robot.find_joints(r"waist_yaw_joint")

        # Link IDs

        # Torso
        self.torso_link_ids, _ = self._robot.find_bodies(r"torso_link")

        # Feet
        self.ankle_x_link_ids, _ = self._robot.find_bodies(r".*_ankle_roll_link")

        # Contact link IDs

        # Critical upper-body contact
        self.critical_contact_link_ids, _ = self.contact_sensors.find_bodies(r"torso_link")

        # Foot contact
        self.ankle_contact_roll_link_ids, _ = self.contact_sensors.find_bodies(r".*_ankle_roll_link")

        # Joint group limits
        self.leg_joint_limits = self.joint_pos_limits[:, self.total_leg_joint_ids]
        self.arm_joint_limits = self.joint_pos_limits[:, self.total_arm_joint_ids]

    # Scene
    def _setup_scene(self):
        # Robot
        self._robot = Articulation(self.cfg.robot)
        self.scene.articulations["robot"] = self._robot

        # Contact sensor
        self.scene.sensors["contact_forces"] = ContactSensor(self.cfg.contact_forces)
        self.contact_sensors = self.scene.sensors["contact_forces"]
        self.contact_sensors.update_period = self.cfg.sim_dt

    # Reset Env
    def _reset_idx(self, env_ids: torch.Tensor):
        super()._reset_idx(env_ids)

    def _pre_physics_step(self, actions: torch.Tensor | dict[str, torch.Tensor]):
        """Pre-process actions before stepping through the physics."""
        self.actions = actions

        if self.cfg.num_agents > 1:
            # Multi Agent
            self.processed_actions = {
                "arm": actions["arm"] * self.cfg.action_scale_factor["arm"][0],
                "leg": actions["leg"] * self.cfg.action_scale_factor["leg"][0],
            }
        else:
            # Single Agent
            self.processed_actions = actions * self.cfg.action_scale_factor

    def _apply_action(self):
        """Apply joint position targets at each physics time-step."""
        if self.cfg.num_agents > 1:
            # Multi Agent
            arm_actions = self.processed_actions["arm"]
            leg_actions = self.processed_actions["leg"]

            self._robot.set_joint_position_target(
                target=self._robot.data.default_joint_pos[:, self.total_arm_joint_ids] + arm_actions,
                joint_ids=self.total_arm_joint_ids,
            )

            self._robot.set_joint_position_target(
                target=self._robot.data.default_joint_pos[:, self.total_leg_joint_ids] + leg_actions,
                joint_ids=self.total_leg_joint_ids,
            )
        else:
            # Single Agent
            self._robot.set_joint_position_target(
                target=self._robot.data.default_joint_pos[:, self._joint_dof_ids] + self.processed_actions,
                joint_ids=self._joint_dof_ids,
            )

    # =========================================================================
    # RL abstract methods
    # =========================================================================
    @abstractmethod
    def _get_observations(self) -> dict[str, torch.Tensor]:
        """Compute and return policy observations."""
        raise NotImplementedError(f"Please implement the '_get_observations' method for {self.__class__.__name__}.")

    @abstractmethod
    def _get_states(self) -> torch.Tensor | None:
        """Compute privileged critic states."""
        raise NotImplementedError(f"Please implement the '_get_states' method for {self.__class__.__name__}.")

    @abstractmethod
    def _get_rewards(self) -> torch.Tensor:
        """Compute and return environment rewards."""
        raise NotImplementedError(f"Please implement the '_get_rewards' method for {self.__class__.__name__}.")

    @abstractmethod
    def _get_dones(self):
        """Compute termination and time-out flags."""
        raise NotImplementedError(f"Please implement the '_get_dones' method for {self.__class__.__name__}.")

    @abstractmethod
    def _compute_intermediate_values(self):
        """Compute intermediate values for observations and rewards."""
        raise NotImplementedError(f"Please implement the '_compute_intermediate_values' method for {self.__class__.__name__}.")