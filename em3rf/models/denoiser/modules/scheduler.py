import math
from dataclasses import dataclass
from typing import Literal, Tuple, Union

import torch
from diffusers import ConfigMixin, SchedulerMixin
from diffusers.configuration_utils import register_to_config
from diffusers.utils import BaseOutput
from pytorch3d import transforms as p3dt


@dataclass
class SE3FlowMatchEulerDiscreteSchedulerOutput(BaseOutput):
    prev_sample: torch.FloatTensor


class SE3FlowMatchEulerDiscreteScheduler(SchedulerMixin, ConfigMixin):
    @register_to_config
    def __init__(
        self,
        num_train_timesteps: int = 1000,
        stochastic_paths: bool = False,
        stochastic_level: float = 0.1,
        min_stochastic_epsilon: float = 0.01,
        sigma_schedule: Literal[
            "linear",
            "piecewise-linear",
            "piecewise-quadratic",
            "exponential",
        ] = "linear",
    ):
        super().__init__()
        timesteps = torch.flip(
            torch.linspace(1, num_train_timesteps, num_train_timesteps), dims=[0]
        )
        sigmas = torch.tensor(
            [self._sigma_schedule(t, num_train_timesteps) for t in timesteps],
            dtype=torch.float32,
        )
        self.timesteps = sigmas * num_train_timesteps
        self.sigmas = sigmas.to("cpu")
        self.sigma_min = self.sigmas[-1].item()
        self.sigma_max = self.sigmas[0].item()

        self._step_index = None
        self._begin_index = None

    def _calc_stochastic_epsilon(self, sigma: torch.FloatTensor):
        return torch.sqrt(
            self.config.get("stochastic_level") ** 2 * sigma * (1 - sigma)
            + self.config.get("min_stochastic_epsilon")
        )

    def _sigma_schedule(
        self,
        t: torch.FloatTensor,
        num_timesteps: int = 1000,
    ):
        t = t * 1000 / num_timesteps  # rescale t to [0, 1000]
        if self.config.get("sigma_schedule") == "linear":
            return t / 1000
        elif self.config.get("sigma_schedule") == "piecewise-linear":
            if t <= 700:
                return t / 700 * 0.1
            else:
                return 0.1 + (t - 700) / 300 * 0.9
        elif self.config.get("sigma_schedule") == "piecewise-quadratic":
            if t <= 700:
                return 0.1 * (t / 700) ** 2
            else:
                return 0.1 + 0.9 * ((t - 700) / 300) ** 2
        elif self.config.get("sigma_schedule") == "exponential":
            return math.exp(-5 * (1 - t / 1000))
        else:
            raise ValueError(
                f"Invalid sigma schedule: {self.config.get('sigma_schedule')}"
            )

    @property
    def step_index(self):
        """
        The index counter for current timestep. It will increase 1 after each scheduler step.
        """
        return self._step_index

    @property
    def begin_index(self):
        """
        The index for the first timestep. It should be set from pipeline with `set_begin_index` method.
        """
        return self._begin_index

    def set_begin_index(self, begin_index: int = 0):
        self._begin_index = begin_index

    def _sigma_to_t(self, sigma: torch.FloatTensor) -> torch.FloatTensor:
        return sigma * self.config.get("num_train_timesteps")

    def set_timesteps(
        self,
        num_inference_steps: int = 50,
        sigmas: torch.FloatTensor = None,
    ):

        if sigmas is None:
            timesteps = torch.flip(
                torch.linspace(1, num_inference_steps, num_inference_steps), dims=[0]
            )
            sigmas = torch.tensor(
                [self._sigma_schedule(t, num_inference_steps) for t in timesteps],
                dtype=torch.float32,
            )
        else:
            num_inference_steps = len(sigmas)

        self.timesteps = sigmas * self.config.get("num_train_timesteps")

        sigmas = torch.cat([sigmas, torch.zeros(1, device=sigmas.device)])
        self.sigmas = sigmas
        self._step_index = None
        self._begin_index = None

    def _scale_noise_for_translation(
        self,
        x_0_trans: torch.FloatTensor,  # (B, 3)
        sigma: torch.FloatTensor,  # (B)
        x_1_trans: torch.FloatTensor,  # (B, 3)
    ) -> Tuple[torch.FloatTensor, torch.FloatTensor]:

        sigma = sigma.unsqueeze(-1)
        x_t_trans = (1 - sigma) * x_0_trans + sigma * x_1_trans
        if self.config.get("stochastic_paths"):
            x_t_trans += torch.randn_like(x_t_trans) * self._calc_stochastic_epsilon(
                sigma
            )

        trans_vec_field = x_1_trans - x_0_trans
        return (x_t_trans, trans_vec_field)

    def _scale_noise_for_rotation(
        self,
        x_0_rot: torch.FloatTensor,  # (B, 4)
        sigma: torch.FloatTensor,  # (B)
        x_1_rot: torch.FloatTensor,  # (B, 4)
    ) -> Tuple[torch.FloatTensor, torch.FloatTensor]:

        sigma = sigma.unsqueeze(-1)
        x_0_rot_mat = p3dt.quaternion_to_matrix(x_0_rot)
        x_1_rot_mat = p3dt.quaternion_to_matrix(x_1_rot)

        rot_vec_field = p3dt.matrix_to_axis_angle(x_1_rot_mat)
        x_t_rot_mat = p3dt.axis_angle_to_matrix(sigma * rot_vec_field) @ x_0_rot_mat
        if self.config.get("stochastic_paths"):
            epsilon_t = self._calc_stochastic_epsilon(sigma)
            x_t_rot_mat = x_t_rot_mat @ p3dt.axis_angle_to_matrix(
                epsilon_t * torch.randn_like(rot_vec_field)
            )

        x_t_rot = p3dt.matrix_to_quaternion(x_t_rot_mat)
        return (x_t_rot, rot_vec_field)

    def scale_noise(
        self,
        sample: torch.FloatTensor,  # (B, 7)
        timestep: torch.FloatTensor,  # (B)
        noise: torch.FloatTensor,  # (B, 7)
    ) -> Tuple[torch.FloatTensor, torch.FloatTensor]:

        sigmas = self.sigmas.to(device=sample.device, dtype=sample.dtype)
        schedule_timesteps = self.timesteps.to(sample.device)
        timestep = timestep.to(sample.device)

        step_indices = [
            self.index_for_timestep(t, schedule_timesteps) for t in timestep
        ]
        sigma = sigmas[step_indices].flatten()

        x_t_trans, trans_vec_field = self._scale_noise_for_translation(
            sample[..., :3], sigma, noise[..., :3]
        )
        x_t_rots, rot_vec_field = self._scale_noise_for_rotation(
            sample[..., 3:], sigma, noise[..., 3:]
        )

        return torch.cat([x_t_trans, x_t_rots], dim=-1), torch.cat(
            [trans_vec_field, rot_vec_field], dim=-1
        )

    def index_for_timestep(self, timestep, schedule_timesteps=None):
        if schedule_timesteps is None:
            schedule_timesteps = self.timesteps

        indices = (schedule_timesteps == timestep).nonzero()
        pos = 1 if len(indices) > 1 else 0

        return indices[pos].item()

    def _init_step_index(self, timestep):
        if self.begin_index is None:
            if isinstance(timestep, torch.Tensor):
                timestep = timestep.to(self.timesteps.device)
            self._step_index = self.index_for_timestep(timestep)
        else:
            self._step_index = self._begin_index

    def _step_for_translation(
        self,
        vec_field: torch.FloatTensor,
        delta_sigma: torch.FloatTensor,
        sample: torch.FloatTensor,
    ) -> torch.FloatTensor:

        prev_sample = sample + delta_sigma * vec_field
        if self.config.get("stochastic_paths"):
            prev_sample += (
                self.config.get("stochastic_level")
                * torch.sqrt(-delta_sigma)
                * torch.randn_like(vec_field)
            )
        return prev_sample

    def _step_for_rotation(
        self,
        vec_field: torch.FloatTensor,
        delta_sigma: torch.FloatTensor,
        sample: torch.FloatTensor,
    ) -> torch.FloatTensor:

        prev_sample = p3dt.axis_angle_to_matrix(
            delta_sigma * vec_field
        ) @ p3dt.quaternion_to_matrix(sample)
        if self.config.get("stochastic_paths"):
            z = (
                self.config.get("stochastic_level")
                * torch.sqrt(-delta_sigma)
                * torch.randn_like(vec_field)
            )
            prev_sample = prev_sample @ p3dt.axis_angle_to_matrix(z)

        prev_sample = p3dt.matrix_to_quaternion(prev_sample)
        return prev_sample

    def step(
        self,
        model_output: torch.FloatTensor,
        timestep: Union[float, torch.FloatTensor],
        sample: torch.FloatTensor,
    ) -> SE3FlowMatchEulerDiscreteSchedulerOutput:

        if self.step_index is None:
            self._init_step_index(timestep)

        sample = sample.to(torch.float32)
        sigma = self.sigmas[self.step_index]
        sigma_next = self.sigmas[self.step_index + 1]
        delta_sigma = sigma_next - sigma

        prev_sample_trans = self._step_for_translation(
            model_output[..., :3],
            delta_sigma,
            sample[..., :3],
        )

        prev_sample_rot = self._step_for_rotation(
            model_output[..., 3:],
            delta_sigma,
            sample[..., 3:],
        )

        prev_sample = torch.cat([prev_sample_trans, prev_sample_rot], dim=-1)
        prev_sample = prev_sample.to(model_output.dtype)

        self._step_index += 1

        return SE3FlowMatchEulerDiscreteSchedulerOutput(prev_sample=prev_sample)

    def __len__(self):
        return self.config.num_train_timesteps
