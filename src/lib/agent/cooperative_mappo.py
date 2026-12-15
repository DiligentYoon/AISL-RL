from typing import Any, Union, Dict, Sequence

import gymnasium as gym
import os
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from lib.model.MLP import ActorInference
from lib.agent.mappo import MAPPO
from lib.buffer.rolloutbuffer import RolloutBuffer

from lib.utils.Learning_rate_scheduler import KLAdaptiveLR
from lib.utils.wrapper_utils import unflatten_tensorized_space

class CooperativeMAPPO(MAPPO):
    def __init__(self,
                 observation_space: gym.Space,
                 state_space: gym.Space,
                 action_space: gym.Space,
                 possible_agents: Sequence[str],
                 model: Dict[str, Union[nn.Module, Dict[str, nn.Module]]],
                 buffer: Dict[str, RolloutBuffer] | None,
                 device: Union[str, torch.device],
                 cfg: Dict) -> None:
        """Cooperative Multi Agent Proximal Policy Optimization with parameter-shared backbone

        This architecture is expanded version of MAPPO for cooperative behaviors.

        Args:
            observation_space: observation space for each policy network
            state_space: state space for each value network
            action_space: action space of each policy network
            possible_agents: Name of all possible agents the environment could generate
            model: Models used by the agent
            buffer: Memory to storage the transitions.
            device: Device on which a tensor/array is or will be allocated (cuda, cpu).
            cfg: Configuration dictionary
        """
        super().__init__(observation_space, state_space, action_space, possible_agents, model, buffer, device, cfg)
        # Shared
        self.shared_actor = self.actors["arm"]

        # One optimizer for the coupled actor; independent critic optimizers.
        self.optimizers = {
            "actor": {"shared": torch.optim.Adam(self.shared_actor.parameters(), lr=self.learning_rate)},
            "critic": {uid: torch.optim.Adam(self.critics[uid].parameters(), lr=self.learning_rate) for uid in self.possible_agents},
        }

        self.optimizer_schedulers = {"actor": {}, "critic": {}}
        if self.learning_rate_scheduler is not None:
            self.optimizer_schedulers["actor"]["shared"] = KLAdaptiveLR(self.optimizers["actor"]["shared"])
            for uid in self.possible_agents:
                self.optimizer_schedulers["critic"][uid] = KLAdaptiveLR(self.optimizers["critic"][uid])

        # Save the shared actor and its optimizer only once.
        self.checkpoint_modules = {
            "shared": {
                "actor": self.shared_actor,
                "actor_optimizer": self.optimizers["actor"]["shared"],
            }
        }
        for uid in self.possible_agents:
            self.checkpoint_modules[uid] = {
                "critic": self.critics[uid],
                "value_standardizer": self.value_standardizers[uid],
                "critic_optimizer": self.optimizers["critic"][uid],
            }

        # State Space for previled learning & Asyncronous Actor Critic
        if self.is_async_actor_critic:
            self.tensors_names = ["observations", "next_observations",
                                  "states", "next_states",
                                  "actions", "action_log_probs",
                                  "value_preds", "rewards",
                                  "truncated", "terminated",
                                  "returns", "advantages"]

            self.tensors_name_for_update = ["observations", "states",
                                            "actions", "action_log_probs",
                                            "value_preds", "returns", "advantages"]
        else:
            self.tensors_names = ["observations", "next_observations",
                                  "actions", "action_log_probs",
                                  "value_preds", "rewards",
                                  "truncated", "terminated",
                                  "returns", "advantages"]

            self.tensors_name_for_update = ["observations",
                                            "actions", "action_log_probs",
                                            "value_preds", "returns", "advantages"]

        # Shared Info
        self.shared_infos = False

        if self.shared_infos:
            self.tensors_names.append("shared_infos")
            self.tensors_name_for_update.append("shared_infos")
            for uid in self.possible_agents:
                if self.buffer is not None:
                    self.buffer[uid].create_tensor("shared_infos", self.shared_actor.num_shared)


    def save(self, path: str, path_onnx: str | None = None) -> None:
        """Save checkpoint and optionally export the shared actor to ONNX."""
        modules = {
            group: {
                name: module.state_dict() for name, module in group_modules.items()
            } for group, group_modules in self.checkpoint_modules.items()
        }

        modules["actor_optimizer_layout"] = "unified_v1"

        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save(modules, path)

        # Export deterministic shared actor
        if path_onnx is not None:
            os.makedirs(os.path.dirname(path_onnx) or ".", exist_ok=True)

            inference_model = copy.deepcopy(ActorInference(self.shared_actor)).cpu().eval()

            dummy_input = torch.zeros((1, sum(inference_model.obs_dims)), dtype=inference_model.obs_mean.dtype)

            with torch.no_grad():
                torch.onnx.export(
                    inference_model,
                    dummy_input,
                    path_onnx,
                    input_names=["observations"],
                    output_names=["actions"],
                    dynamic_axes={
                        "observations": {0: "batch"},
                        "actions": {0: "batch"},
                    },
                    opset_version=17,
            )

    def load(self, path, load_optimizers: bool = True):
        modules = torch.load(path, map_location=self.device)
        if not isinstance(modules, dict):
            raise RuntimeError(f"Invalid checkpoint: {path}")

        # Old checkpoints contain three separate actor optimizers.
        if load_optimizers and modules.get("actor_optimizer_layout") != "unified_v1":
            raise RuntimeError("Incompatible actor optimizer layout.")

        for group, group_modules in self.checkpoint_modules.items():
            for name, module in group_modules.items():
                if not load_optimizers and name.endswith("_optimizer"):
                    continue
                module.load_state_dict(modules[group][name])

    def act(self, observations, infos, timestep, deterministic = False, update_rms = False):
        """
        Process the environment's observations to make a decision (actions) using the main policy

        Args:
            observations(torch.Tensor): Environment's observations
            infos(dict[str, torch.Tensor]): Environment's additional information for RMA Functionality
            timestep(int): Current timestep
            deterministic(bool): Deterministic action (No Gaussian)
            update_rms(bool): Retained for caller compatibility. RMS is updated only between rollouts.

        Returns:
            actions : RL actions
            log_prob : Log probability of RL actions
            entropy : Entropy of RL actions
        """
        # From Tensor to Dict
        observations = unflatten_tensorized_space(self.observation_space, observations)

        # Shared Action Processing
        raw_actions, log_probs, entropies = self.shared_actor(observations=observations,
                                                              shared_infos=infos,
                                                              taken_actions=None,
                                                              deterministic=deterministic,
                                                              update_rms=update_rms)
        # From Dict to Tensor
        data = []
        for uid in self.possible_agents:
            data.append((raw_actions[uid], log_probs[uid], entropies[uid]))

        raw_actions  = torch.cat([d[0] for d in data], dim=-1) # [B, A]
        log_probs = torch.stack([d[1] for d in data], dim=-1) # [B, A]
        entropy  = torch.stack([d[2] for d in data], dim=-1) # [A]

        return raw_actions, log_probs, entropy


    def insert_data(self,
                    observations: torch.Tensor,
                    states: Union[torch.Tensor | None],
                    actions: torch.Tensor,
                    action_log_probs: torch.Tensor,
                    rewards: torch.Tensor,
                    next_observations: torch.Tensor,
                    next_states: Union[torch.Tensor | None],
                    truncated: torch.Tensor,
                    terminated: torch.Tensor,
                    infos: Any) -> None:

        """
        Record an environment transition in buffer

        Args:
            observations: observations
            states: states of the environment used to make the decision
            actions: Actions taken by the agent
            rewards: Instant rewards achieved by the current actions
            next_observations: Next observations of the environment
            next_states: Next states of the environment
            done: Signals to indicate that episodes have done
            infos: Additional information about the environment
        """
        # Unflatten from Tensor to Dict
        observations = unflatten_tensorized_space(self.observation_space, observations)
        next_observations = unflatten_tensorized_space(self.observation_space, next_observations)
        actions = unflatten_tensorized_space(self.action_space, actions)
        if states is not None:
            states = unflatten_tensorized_space(self.state_space, states)
            next_states = unflatten_tensorized_space(self.state_space, next_states)
        # Reshape for multi agent scale [B * N, 1] -> [B, N]
        buffer_action_log_probs = action_log_probs.view(-1, self.num_agents).clone()
        buffer_rewards = rewards.view(-1, self.num_agents).clone()

        critic_inputs = states if states is not None else observations


        for i, uid in enumerate(self.possible_agents):
            with torch.no_grad():
                value_preds, _, _ = self.critics[uid](critic_inputs[uid], update_rms=False) # [E, 1]
                value_preds = self.value_standardizers[uid].destandardize(value_preds)

            # time-limit (truncation) bootstrapping
            if self.time_limit_bootstrap:
                buffer_rewards[:, i:i+1] += self.discount_factor * value_preds * truncated # [E, 1]

            if self.shared_infos:
                # Additional Info Extraction
                shared_infos = infos.get("shared_infos")

            if self.is_async_actor_critic:
                if self.shared_infos:
                    self.buffer[uid].add_samples(observations=observations[uid],
                                                states=states[uid],
                                                actions=actions[uid],
                                                rewards=buffer_rewards[:, i].unsqueeze(-1),
                                                next_observations=next_observations[uid],
                                                next_states=next_states[uid],
                                                truncated=truncated,
                                                terminated=terminated,
                                                action_log_probs=buffer_action_log_probs[:, i].unsqueeze(-1),
                                                value_preds=value_preds,
                                                shared_infos=shared_infos)
                else:
                    self.buffer[uid].add_samples(observations=observations[uid],
                                                states=states[uid],
                                                actions=actions[uid],
                                                rewards=buffer_rewards[:, i].unsqueeze(-1),
                                                next_observations=next_observations[uid],
                                                next_states=next_states[uid],
                                                truncated=truncated,
                                                terminated=terminated,
                                                action_log_probs=buffer_action_log_probs[:, i].unsqueeze(-1),
                                                value_preds=value_preds)
            else:
                if self.shared_infos:
                     self.buffer[uid].add_samples(observations=observations[uid],
                                                  actions=actions[uid],
                                                  rewards=buffer_rewards[:, i].unsqueeze(-1),
                                                  next_observations=next_observations[uid],
                                                  truncated=truncated,
                                                  terminated=terminated,
                                                  action_log_probs=buffer_action_log_probs[:, i].unsqueeze(-1),
                                                  value_preds=value_preds,
                                                  shared_infos=shared_infos)
                else:
                    self.buffer[uid].add_samples(observations=observations[uid],
                                                actions=actions[uid],
                                                rewards=buffer_rewards[:, i].unsqueeze(-1),
                                                next_observations=next_observations[uid],
                                                truncated=truncated,
                                                terminated=terminated,
                                                action_log_probs=buffer_action_log_probs[:, i].unsqueeze(-1),
                                                value_preds=value_preds)


    def update(self) -> tuple[float, float, float, float, None]:
        """
        Algorithm's main update step
        """
        for uid in self.possible_agents:
            with torch.no_grad():
                critic_input = self.buffer[uid].get_tensor_by_name("next_states")[-1] if self.is_async_actor_critic else self.buffer[uid].get_tensor_by_name("next_observations")[-1]
                last_values, _, _ = self.critics[uid](critic_input, update_rms=False)
                last_values = self.value_standardizers[uid].destandardize(last_values)


            # GAE Calculation
            self.buffer[uid].compute_gae(last_values, self.discount_factor, self.gae_lambda)

            # Value Standardization
            value_preds = self.value_standardizers[uid].standardize(self.buffer[uid].get_tensor_by_name("value_preds").reshape(-1, 1), update=True)
            returns = self.value_standardizers[uid].standardize(self.buffer[uid].get_tensor_by_name("returns").reshape(-1, 1), update=True)
            self.buffer[uid].set_tensor_by_name("value_preds", value_preds.reshape(self.buffer[uid].buffer_size, -1, 1))
            self.buffer[uid].set_tensor_by_name("returns", returns.reshape(self.buffer[uid].buffer_size, -1, 1))

            self.set_running_mode(mode="train", uid=uid)

        # ==== Cooperative Training Pipeline ====

        # Loss initialization
        cumulative_policy_loss = 0
        cumulative_entropy_loss = 0
        cumulative_value_loss = 0

        # Parameter Update
        kl_divergences = {uid: [] for uid in self.possible_agents}

        # Sample mini batch (Indexing Sharing)
        indexes = torch.randperm(len(self.buffer["arm"]), dtype=torch.long)

        # Sampling Proactive-Reactive Mini Batch
        mini_batches_a = self.buffer["arm"].sample_by_index(
            names=self.tensors_name_for_update,
            indexes=indexes,
            mini_batches=self.mini_batches)

        mini_batches_l = self.buffer["leg"].sample_by_index(
            names=self.tensors_name_for_update,
            indexes=indexes,
            mini_batches=self.mini_batches
        )


        for epoch in range(self.learning_epochs):
            epoch_kl = {uid: [] for uid in self.possible_agents}
            for mb_a, mb_l in zip(mini_batches_a, mini_batches_l):
                # (mini batch size, Data-specific)
                if self.is_async_actor_critic:
                    if self.shared_infos:
                        (sampled_observations_a,
                        sampled_states_a,
                        sampled_actions_a,
                        sampled_action_log_probs_a,
                        sampled_value_preds_a,
                        sampled_returns_a,
                        sampled_advantages_a,
                        sampled_infos_a) = mb_a

                        (sampled_observations_l,
                        sampled_states_l,
                        sampled_actions_l,
                        sampled_action_log_probs_l,
                        sampled_value_preds_l,
                        sampled_returns_l,
                        sampled_advantages_l,
                        sampled_infos_l) = mb_l

                        shared_info = sampled_infos_a

                    else:
                        (sampled_observations_a,
                        sampled_states_a,
                        sampled_actions_a,
                        sampled_action_log_probs_a,
                        sampled_value_preds_a,
                        sampled_returns_a,
                        sampled_advantages_a) = mb_a

                        (sampled_observations_l,
                        sampled_states_l,
                        sampled_actions_l,
                        sampled_action_log_probs_l,
                        sampled_value_preds_l,
                        sampled_returns_l,
                        sampled_advantages_l) = mb_l

                        shared_info = {}

                    actor_input = {
                        "arm": sampled_observations_a,
                        "leg": sampled_observations_l
                    }

                    critic_input = {
                        "arm": sampled_states_a,
                        "leg": sampled_states_l
                    }

                else:
                    if self.shared_infos:
                        (sampled_observations_a,
                        sampled_actions_a,
                        sampled_action_log_probs_a,
                        sampled_value_preds_a,
                        sampled_returns_a,
                        sampled_advantages_a,
                        sampled_infos_a) = mb_a

                        (sampled_observations_l,
                        sampled_actions_l,
                        sampled_action_log_probs_l,
                        sampled_value_preds_l,
                        sampled_returns_l,
                        sampled_advantages_l,
                        sampled_infos_l) = mb_l

                        shared_info = sampled_infos_a

                    else:
                        (sampled_observations_a,
                        sampled_actions_a,
                        sampled_action_log_probs_a,
                        sampled_value_preds_a,
                        sampled_returns_a,
                        sampled_advantages_a) = mb_a

                        (sampled_observations_l,
                        sampled_actions_l,
                        sampled_action_log_probs_l,
                        sampled_value_preds_l,
                        sampled_returns_l,
                        sampled_advantages_l) = mb_l

                        shared_info = {}

                    actor_input = {
                        "arm": sampled_observations_a,
                        "leg": sampled_observations_l
                    }

                    critic_input = {
                        "arm": sampled_observations_a,
                        "leg": sampled_observations_l
                    }

                sampled_actions = {
                    "arm": sampled_actions_a,
                    "leg": sampled_actions_l
                }

                sampled_action_log_probs = {
                    "arm": sampled_action_log_probs_a,
                    "leg": sampled_action_log_probs_l
                }

                sampled_value_preds = {
                    "arm": sampled_value_preds_a,
                    "leg": sampled_value_preds_l,
                }

                sampled_returns = {
                    "arm": sampled_returns_a,
                    "leg": sampled_returns_l
                }

                sampled_advantages = {
                    "arm": sampled_advantages_a,
                    "leg": sampled_advantages_l
                }


                _, new_log_probs, new_entropy = self.shared_actor(observations=actor_input,
                                                                  shared_infos=shared_info,
                                                                  taken_actions=sampled_actions,
                                                                  deterministic=False,
                                                                  update_rms=not epoch)
                # Loss calculation
                policy_losses = {}
                value_losses = {}
                entropy_losses = {}
                for uid in self.possible_agents:
                    # Shape syncronization
                    if len(new_log_probs[uid].shape) == 1:
                        new_log_probs[uid] = new_log_probs[uid].unsqueeze(-1)

                    # Compute approximate KL divergence
                    with torch.no_grad():
                        ratio = new_log_probs[uid] - sampled_action_log_probs[uid]
                        kl_divergence = ((torch.exp(ratio) - 1) - ratio).mean()
                        kl_divergences[uid].append(kl_divergence)
                        epoch_kl[uid].append(kl_divergence)

                    # Compute entropy loss
                    if self.entropy_loss_scale:
                        entropy_losses[uid] = -self.entropy_loss_scale * new_entropy[uid]
                    else:
                        entropy_losses[uid] = 0

                    # Compute Policy loss
                    ratio = torch.exp(new_log_probs[uid] - sampled_action_log_probs[uid])
                    surrogate = sampled_advantages[uid] * ratio
                    surrogate_clipped = sampled_advantages[uid] * torch.clip(
                        ratio, 1.0 - self.ratio_clip, 1.0 + self.ratio_clip)
                    policy_loss = -torch.min(surrogate, surrogate_clipped).mean()

                    # Compute value loss
                    predicted_values, _, _ = self.critics[uid](critic_input[uid], update_rms=not epoch)
                    if self.clip_predicted_values:
                        predicted_values = sampled_value_preds[uid] + torch.clip(
                            predicted_values - sampled_value_preds[uid], min=-self.value_clip, max=self.value_clip
                        )
                    value_loss = self.value_loss_scale * F.mse_loss(sampled_returns[uid], predicted_values)

                    # Store Loss Info
                    policy_losses[uid] = policy_loss
                    value_losses[uid] = value_loss

                # Retain the original agent-wise PPO objectives.
                policy_total = sum(policy_losses[uid] + entropy_losses[uid] for uid in self.possible_agents)
                value_total = sum(value_losses.values())

                # Accumulate both policy gradients before changing any parameter.
                self.optimizers["actor"]["shared"].zero_grad(set_to_none=True)
                for uid in self.possible_agents:
                    self.optimizers["critic"][uid].zero_grad(set_to_none=True)

                policy_total.backward()
                value_total.backward()

                if self.grad_norm_clip > 0:
                    nn.utils.clip_grad_norm_(self.shared_actor.parameters(), self.grad_norm_clip)
                    for uid in self.possible_agents:
                        nn.utils.clip_grad_norm_(self.critics[uid].parameters(), self.grad_norm_clip)

                self.optimizers["actor"]["shared"].step()
                for uid in self.possible_agents:
                    self.optimizers["critic"][uid].step()

                # Update cumulative losses
                cumulative_policy_loss += policy_total.item()
                cumulative_value_loss += value_total.item()
                if self.entropy_loss_scale:
                    cumulative_entropy_loss += (entropy_losses["arm"] + entropy_losses["leg"]).item()

            if self.learning_rate_scheduler is not None:
                # Use this epoch's KL for scheduling, not the cumulative KL.
                kl_mean = {
                    uid: torch.stack(epoch_kl[uid]).mean().item()
                    for uid in self.possible_agents
                }
                self.optimizer_schedulers["actor"]["shared"].step(max(kl_mean.values()))
                for uid in self.possible_agents:
                    # self.optimizer_schedulers["critic"][uid].step(kl_mean[uid])
                    self.optimizer_schedulers["critic"][uid].step(max(kl_mean.values()))

        self.set_running_mode("eval")
        mean_policy_loss = cumulative_policy_loss / (self.learning_epochs * self.mini_batches * self.num_agents)
        mean_value_loss = cumulative_value_loss / (self.learning_epochs * self.mini_batches * self.num_agents)
        mean_entropy_loss = cumulative_entropy_loss / (self.learning_epochs * self.mini_batches * self.num_agents)
        mean_kl_divergence = torch.stack([kl for uid in self.possible_agents for kl in kl_divergences[uid]]).mean().item()

        return mean_policy_loss, mean_value_loss, mean_entropy_loss, mean_kl_divergence, None
