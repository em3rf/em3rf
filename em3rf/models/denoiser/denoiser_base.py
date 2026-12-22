"""
Adapted from puzzlefusion++
https://github.com/eric-zqwang/puzzlefusion-plusplus
"""

import json
import os
from functools import partial
from typing import Tuple

import lightning as L
import pytorch3d.transforms as transforms
import torch
import torch.nn as nn
from diffusers import SchedulerMixin
from scipy.spatial.transform import Rotation as R

from .modules.evaluation.evaluator import (
    calc_part_acc,
    calc_part_acc_weighted,
    calc_qpos,
    calc_shape_cd,
    calc_shape_cd_weighted,
    rot_metrics,
    trans_metrics,
)


class DenoiserBase(L.LightningModule):
    def __init__(
        self,
        feature_extractor_ckpt: str,
        feature_extractor: L.LightningModule,
        denoiser: nn.Module,
        noise_scheduler: SchedulerMixin,
        val_noise_scheduler: SchedulerMixin,
        optimizer: "partial[torch.optim.Optimizer]",
        lr_scheduler: "partial[torch.optim.lr_scheduler._LRScheduler]" = None,
        inference_config: dict = None,
        **kwargs,
    ):
        super().__init__()
        self.feature_extractor = feature_extractor
        self.denoiser = denoiser
        self.noise_scheduler = noise_scheduler
        self.val_noise_scheduler = val_noise_scheduler
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.inference_config = inference_config or dict()

        if feature_extractor_ckpt is not None:
            self.feature_extractor.load_state_dict(
                torch.load(
                    feature_extractor_ckpt,
                    map_location="cpu",
                    weights_only=True,
                )["state_dict"]
            )

        self.feature_extractor.requires_grad_(False).eval()

        self.rmse_r_list = []
        self.rmse_t_list = []
        self.acc_list = []
        self.cd_list = []
        self.qpos_list = []

    def train(self, mode: bool = True):
        super().train(mode)
        self.feature_extractor.eval()
        return self

    def _extract_features(self, data_dict: dict):
        points = self.feature_extractor(data_dict)["point"]
        points["batch"] = points["batch"].clone()
        return points

    def log_metrics(
        self,
        metrics: dict,
        prefix: str = "",
    ):
        for metric_name, metric_value in metrics.items():
            self.log(
                f"{prefix}/{metric_name}",
                metric_value,
                on_step=True,
                on_epoch=False,
                prog_bar=True,
                sync_dist=True,
            )

    def training_step(self, data_dict: dict):
        output_dict = self(data_dict)
        loss_dict, counted_losses = self._loss(data_dict, output_dict)

        total_loss = 0
        for loss_name, loss_value in loss_dict.items():
            if loss_name in counted_losses:
                total_loss += loss_value

        self.log_metrics(loss_dict, prefix="train")
        return total_loss

    def validation_step(self, data_dict: dict):
        output_dict = self(data_dict)
        loss_dict, _ = self._loss(data_dict, output_dict)
        self.log_metrics(loss_dict, prefix="val")

        points_per_part = data_dict["points_per_part"]
        part_valids = points_per_part != 0
        part_scale = data_dict["scale"][part_valids]  # (valid_P, 1)
        ref_part = data_dict["ref_part"][part_valids]  # (valid_P,)
        pts = data_dict["pointclouds"]
        B, P = points_per_part.shape

        gt_trans = data_dict["translations"][part_valids]  # (valid_P, 3)
        gt_rots = data_dict["quaternions"][part_valids]  # (valid_P, 4)
        gt_trans_and_rots = torch.cat([gt_trans, gt_rots], dim=-1)  # (valid_P, 7)

        noisy_trans_and_rots = torch.randn(
            gt_trans_and_rots.shape, device=self.device
        )  
        noise_rots = (
            torch.tensor(R.random(gt_rots.size(0)).as_quat()).float().to(self.device)
        )[..., [3, 0, 1, 2]]
        noisy_trans_and_rots[..., 3:] = noise_rots

        reference_gt_and_rots = torch.zeros_like(gt_trans_and_rots, device=self.device)
        reference_gt_and_rots[ref_part] = gt_trans_and_rots[ref_part]
        noisy_trans_and_rots[ref_part] = reference_gt_and_rots[ref_part]

        all_steps_preds = []

        latent = self._extract_features(data_dict)
        self.val_noise_scheduler.set_timesteps(
            num_inference_steps=self.inference_config.get("num_inference_steps", 20)
        )

        for t in self.val_noise_scheduler.timesteps:
            timesteps = t.reshape(-1).repeat(len(noisy_trans_and_rots)).to(self.device)
            denoiser_out = self.denoiser(
                x=noisy_trans_and_rots,
                timesteps=timesteps,
                latent=latent,
                part_valids=part_valids,
                scale=part_scale,
                ref_part=ref_part,
            )
            model_pred = denoiser_out["pred"]
            noisy_trans_and_rots = self.val_noise_scheduler.step(
                model_pred, t, noisy_trans_and_rots
            ).prev_sample
            noisy_trans_and_rots[ref_part] = reference_gt_and_rots[ref_part].to(
                dtype=noisy_trans_and_rots.dtype
            )
            all_steps_preds.append(noisy_trans_and_rots.clone())

        pred_trans = noisy_trans_and_rots[..., :3].detach()
        pred_rots = noisy_trans_and_rots[..., 3:].detach()

        pred_trans_padded = torch.zeros(
            (B, P, 3), device=pred_trans.device, dtype=pred_trans.dtype
        )
        pred_rots_padded = torch.zeros(
            (B, P, 4), device=pred_rots.device, dtype=pred_rots.dtype
        )
        gt_trans_padded = torch.zeros(
            (B, P, 3), device=gt_trans.device, dtype=pred_trans.dtype
        )
        gt_rots_padded = torch.zeros(
            (B, P, 4), device=gt_rots.device, dtype=pred_rots.dtype
        )
        pred_trans_padded[part_valids] = pred_trans
        pred_rots_padded[part_valids] = pred_rots
        gt_trans_padded[part_valids] = gt_trans.to(dtype=gt_trans_padded.dtype)
        gt_rots_padded[part_valids] = gt_rots.to(dtype=gt_rots_padded.dtype)


        if pts.ndim == 4:
            B, P, N, C = pts.shape
            # (B, P, N, 1)
            expanded_part_scale = data_dict["scale"].unsqueeze(-1).expand(-1, -1, N, -1)
            pts = pts * expanded_part_scale  # (B, P, N, 3)

            acc, _, _ = calc_part_acc(
                pts,
                trans1=pred_trans_padded,
                trans2=gt_trans_padded,
                rot1=pred_rots_padded,
                rot2=gt_rots_padded,
                valids=part_valids,
                points_per_part=points_per_part,
            )

            shape_cd = calc_shape_cd(
                pts,
                trans1=pred_trans_padded,
                trans2=gt_trans_padded,
                rot1=pred_rots_padded,
                rot2=gt_rots_padded,
                valids=part_valids,
                points_per_part=points_per_part,
            )
        else:
            B, N_sum, C = pts.shape
            scale = data_dict["scale"][part_valids]
            scale = scale.repeat_interleave(points_per_part[part_valids], dim=0)
            pts = (pts.view(-1, C) * scale).view(B, N_sum, C)

            acc = calc_part_acc_weighted(
                pts,
                gt_trans=gt_trans,
                gt_rots=gt_rots,
                pred_trans=pred_trans,
                pred_rots=pred_rots,
                points_per_part=points_per_part,
                part_valids=part_valids,
                part_valids_wo_redundancy=part_valids,
            )

            shape_cd = calc_shape_cd_weighted(
                pts,
                gt_trans=gt_trans,
                gt_rots=gt_rots,
                pred_trans=pred_trans,
                pred_rots=pred_rots,
                points_per_part=points_per_part,
                part_valids=part_valids,
                part_valids_wo_redundancy=part_valids,
            )

            qpos = calc_qpos(
                pts,
                gt_trans,
                gt_rots,
                pred_trans,
                pred_rots,
                points_per_part,
                part_valids,
            )

        rmse_r = rot_metrics(pred_rots_padded, gt_rots_padded, part_valids, "rmse")
        rmse_t = trans_metrics(pred_trans_padded, gt_trans_padded, part_valids, "rmse")

        self.acc_list.append(acc)
        self.rmse_r_list.append(rmse_r)
        self.rmse_t_list.append(rmse_t)
        self.cd_list.append(shape_cd)
        self.qpos_list.append(qpos)

        return output_dict

    def test_step(self, data_dict, idx):
        output_dict = self(data_dict)
        loss_dict, _ = self._loss(data_dict, output_dict)
        self.log_metrics(loss_dict, prefix="test")

        points_per_part = data_dict["points_per_part"]
        part_valids = points_per_part != 0
        part_scale = data_dict["scale"][part_valids]  # (valid_P, 1)
        ref_part = data_dict["ref_part"][part_valids]  # (valid_P,)
        if self.inference_config.get("anchor_free", False):
            ref_part = torch.zeros_like(ref_part, dtype=torch.bool)
        pts = data_dict["pointclouds"]
        B, P = points_per_part.shape

        gt_trans = data_dict["translations"][part_valids]  # (valid_P, 3)
        gt_rots = data_dict["quaternions"][part_valids]  # (valid_P, 4)
        gt_trans_and_rots = torch.cat([gt_trans, gt_rots], dim=-1)  # (valid_P, 7)

        noisy_trans_and_rots = torch.randn(
            gt_trans_and_rots.shape, device=self.device
        )  # (valid_P, 7)

        noise_rots = (
            torch.tensor(R.random(gt_rots.size(0)).as_quat()).float().to(self.device)
        )[..., [3, 0, 1, 2]]
        noisy_trans_and_rots[..., 3:] = noise_rots

        reference_gt_and_rots = torch.zeros_like(gt_trans_and_rots, device=self.device)
        reference_gt_and_rots[ref_part] = gt_trans_and_rots[ref_part]

        num_parts_cum = nn.functional.pad(
            torch.cumsum(data_dict["num_parts"], dim=-1), (1, 0), value=0
        )
        all_steps_preds = []

        noisy_trans_and_rots[ref_part] = reference_gt_and_rots[ref_part]

        noisy_trans_and_rots = noisy_trans_and_rots.half()
        reference_gt_and_rots = reference_gt_and_rots.half()
        gt_trans_and_rots = gt_trans_and_rots.half()

        for iter in range(self.inference_config.get("max_iters", 1)):
            latent = self._extract_features(data_dict)

            if self.inference_config.get("one_step_init", False) and iter == 0:
                self.val_noise_scheduler.set_timesteps(1)
                t = self.val_noise_scheduler.timesteps[0]
                timesteps = (
                    t.reshape(-1)
                    .repeat(len(noisy_trans_and_rots))
                    .to(noisy_trans_and_rots.device)
                )
                denoiser_out = self.denoiser(
                    x=noisy_trans_and_rots,
                    timesteps=timesteps,
                    latent=latent,
                    part_valids=part_valids,
                    scale=part_scale,
                    ref_part=ref_part,
                )
                model_pred = denoiser_out["pred"]

                noisy_trans_and_rots = self.val_noise_scheduler.step(
                    model_pred, t, noisy_trans_and_rots
                ).prev_sample  # (valid_P, 7)
                noisy_trans_and_rots[ref_part] = reference_gt_and_rots[ref_part].to(
                    dtype=noisy_trans_and_rots.dtype
                )
                all_steps_preds.append(noisy_trans_and_rots.clone())

            self.val_noise_scheduler.set_timesteps(
                num_inference_steps=self.inference_config.get("num_inference_steps", 20)
            )

            for t in self.val_noise_scheduler.timesteps:
                timesteps = (
                    t.reshape(-1).repeat(len(noisy_trans_and_rots)).to(self.device)
                )
                denoiser_out = self.denoiser(
                    x=noisy_trans_and_rots,
                    timesteps=timesteps,
                    latent=latent,
                    part_valids=part_valids,
                    scale=part_scale,
                    ref_part=ref_part,
                )
                model_pred = denoiser_out["pred"]

                noisy_trans_and_rots = self.val_noise_scheduler.step(
                    model_pred, t, noisy_trans_and_rots
                ).prev_sample  # (valid_P, 7)
                noisy_trans_and_rots[ref_part] = reference_gt_and_rots[ref_part].to(
                    dtype=noisy_trans_and_rots.dtype
                )
                all_steps_preds.append(noisy_trans_and_rots.clone())

        pred_trans = noisy_trans_and_rots[..., :3].detach()  # (valid_P, 3)
        pred_rots = noisy_trans_and_rots[..., 3:].detach()  # (valid_P, 4)

        if self.inference_config.get("anchor_free", False):
            ref_part = data_dict["ref_part"][part_valids]
            ref_part_gt_trans = gt_trans_and_rots[ref_part, :3]
            ref_part_gt_quat = gt_trans_and_rots[ref_part, 3:]
            ref_part_pred_trans = noisy_trans_and_rots[ref_part, :3]
            ref_part_pred_quat = noisy_trans_and_rots[ref_part, 3:]
            rot_alignment = transforms.quaternion_multiply(
                ref_part_gt_quat, transforms.quaternion_invert(ref_part_pred_quat)
            )
            trans_alignment = ref_part_gt_trans - transforms.quaternion_apply(
                rot_alignment, ref_part_pred_trans
            )
            rot_alignment = rot_alignment.repeat_interleave(
                data_dict["num_parts"], dim=0
            )
            trans_alignment = trans_alignment.repeat_interleave(
                data_dict["num_parts"], dim=0
            )
            pred_trans = (
                transforms.quaternion_apply(rot_alignment, pred_trans) + trans_alignment
            )
            pred_rots = transforms.quaternion_multiply(rot_alignment, pred_rots)

        pred_trans_padded = torch.zeros(
            (B, P, 3), device=pred_trans.device, dtype=pred_trans.dtype
        )
        pred_rots_padded = torch.zeros(
            (B, P, 4), device=pred_rots.device, dtype=pred_rots.dtype
        )
        gt_trans_padded = torch.zeros(
            (B, P, 3), device=gt_trans.device, dtype=pred_trans.dtype
        )
        gt_rots_padded = torch.zeros(
            (B, P, 4), device=gt_rots.device, dtype=pred_rots.dtype
        )

        pred_trans_padded[part_valids] = pred_trans
        pred_rots_padded[part_valids] = pred_rots
        gt_trans_padded[part_valids] = gt_trans.to(dtype=gt_trans_padded.dtype)
        gt_rots_padded[part_valids] = gt_rots.to(dtype=gt_rots_padded.dtype)

        num_parts_wo_redundancy = (
            data_dict["num_parts"] - data_dict["redundancy"]
        )  # (B,)

        part_valids_wo_redundancy = (
            torch.cumsum(part_valids, dim=-1) <= num_parts_wo_redundancy[:, None]
        ) & part_valids


        if pts.ndim == 4:
            B, P, N, C = pts.shape
            expanded_part_scale = data_dict["scale"].unsqueeze(-1).expand(-1, -1, N, -1)
            pts = pts * expanded_part_scale  # (B, P, N, 3)

            acc, _, _ = calc_part_acc(
                pts,
                trans1=pred_trans_padded,
                trans2=gt_trans_padded,
                rot1=pred_rots_padded,
                rot2=gt_rots_padded,
                valids=part_valids_wo_redundancy,
            )

            shape_cd = calc_shape_cd(
                pts,
                trans1=pred_trans_padded,
                trans2=gt_trans_padded,
                rot1=pred_rots_padded,
                rot2=gt_rots_padded,
                valids=part_valids_wo_redundancy,
            )
        else:
            B, N_sum, C = pts.shape
            scale = data_dict["scale"][part_valids]
            scale = scale.repeat_interleave(points_per_part[part_valids], dim=0)
            pts = (pts.view(-1, C) * scale).view(B, N_sum, C)

            acc = calc_part_acc_weighted(
                pts,
                gt_trans=gt_trans,
                gt_rots=gt_rots,
                pred_trans=pred_trans,
                pred_rots=pred_rots,
                points_per_part=points_per_part,
                part_valids=part_valids,
                part_valids_wo_redundancy=part_valids_wo_redundancy,
            )

            shape_cd = calc_shape_cd_weighted(
                pts,
                gt_trans=gt_trans,
                gt_rots=gt_rots,
                pred_trans=pred_trans,
                pred_rots=pred_rots,
                points_per_part=points_per_part,
                part_valids=part_valids,
                part_valids_wo_redundancy=part_valids_wo_redundancy,
            )

            qpos = calc_qpos(
                pts,
                gt_trans,
                gt_rots,
                pred_trans,
                pred_rots,
                points_per_part,
                part_valids,
            )

        rmse_r = rot_metrics(
            pred_rots_padded, gt_rots_padded, part_valids_wo_redundancy, "rmse"
        )
        rmse_t = trans_metrics(
            pred_trans_padded, gt_trans_padded, part_valids_wo_redundancy, "rmse"
        )

        self.acc_list.append(acc)
        self.rmse_r_list.append(rmse_r)
        self.rmse_t_list.append(rmse_t)
        self.cd_list.append(shape_cd)
        self.qpos_list.append(qpos)

        if self.inference_config.get("write_to_json", True):
            save_dir = os.path.join(self.trainer.log_dir, "json_results")
            os.makedirs(
                save_dir,
                exist_ok=True,
            )
            for b in range(B):
                data = {
                    "name": data_dict["name"][b],
                    "num_parts": data_dict["num_parts"][b].detach().item(),
                    "gt_trans_rots": gt_trans_and_rots[
                        num_parts_cum[b] : num_parts_cum[b + 1]
                    ]
                    .detach()
                    .tolist(),
                    "pred_trans_rots": [
                        all_steps_preds[step_idx][
                            num_parts_cum[b] : num_parts_cum[b + 1]
                        ]
                        .detach()
                        .tolist()
                        for step_idx in range(len(all_steps_preds))
                    ],
                    "part_acc": acc[b].detach().item(),
                    "rmse_t": rmse_t[b].detach().item(),
                    "rmse_t_x100": rmse_t[b].detach().item() * 100,
                    "rmse_r": rmse_r[b].detach().item(),
                    "shape_cd": shape_cd[b].detach().item(),
                    "qpos": qpos[b].detach().item(),
                    "removal_pieces": data_dict["removal_pieces"][b],
                    "redundant_pieces": data_dict["redundant_pieces"][b],
                    "pieces": data_dict["pieces"][b],
                    "mesh_scale": data_dict["mesh_scale"][b].detach().item(),
                    "assembly_center": data_dict["assembly_center"][b].tolist(),
                    "init_rot": data_dict["init_rot"][b].detach().tolist(),
                }

                json.dump(
                    data,
                    open(
                        os.path.join(
                            save_dir,
                            f"{data_dict['index'][b].item()}.json",
                        ),
                        "w",
                    ),
                )

    def on_test_epoch_end(self):
        return self.on_validation_epoch_end()

    def on_validation_epoch_end(self):
        total_acc = torch.mean(torch.cat(self.acc_list))
        total_rmse_t = torch.mean(torch.cat(self.rmse_t_list))
        total_rmse_r = torch.mean(torch.cat(self.rmse_r_list))
        total_shape_cd = torch.mean(torch.cat(self.cd_list))
        total_qpos = torch.mean(torch.cat(self.qpos_list))

        self.log("eval/part_acc", total_acc, sync_dist=True)
        self.log("eval/rmse_t", total_rmse_t, sync_dist=True)
        self.log("eval/rmse_t_x100", total_rmse_t * 100, sync_dist=True)
        self.log("eval/rmse_r", total_rmse_r, sync_dist=True)
        self.log("eval/shape_cd", total_shape_cd, sync_dist=True)
        self.log("eval/qpos", total_qpos, sync_dist=True)
        self.acc_list = []
        self.rmse_t_list = []
        self.rmse_r_list = []
        self.cd_list = []
        self.qpos_list = []
        return total_acc, total_rmse_t, total_rmse_r, total_shape_cd, total_qpos

    def configure_optimizers(self):
        optimizer = self.optimizer(
            self.parameters(),
        )

        if self.lr_scheduler is None:
            return {
                "optimizer": optimizer,
            }

        lr_scheduler = self.lr_scheduler(optimizer)
        return {
            "optimizer": optimizer,
            "lr_scheduler": lr_scheduler,
        }

    def _loss(
        self, data_dict: dict, output_dict: dict
    ) -> Tuple[dict[str, torch.Tensor], set[str]]:
        raise NotImplementedError

    def forward(self, data_dict: dict):
        raise NotImplementedError
