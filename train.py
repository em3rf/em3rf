from typing import List

import hydra
import lightning as L
from lightning.pytorch.loggers import Logger
from omegaconf import DictConfig, OmegaConf


@hydra.main(version_base="1.3", config_path="./configs", config_name="train")
def main(cfg: DictConfig):
    if cfg.get("model") is None:
        raise ValueError(
            "Model configuration is missing, please specify a model to train."
        )

    if "feature_extractor_ckpt" in cfg.model and not (
        cfg.model.feature_extractor_ckpt or cfg.ckpt_path
    ):
        raise ValueError(
            "Stage two requires a pretrained encoder or a full resume checkpoint."
        )

    if cfg.get("seed") is not None:
        L.seed_everything(cfg.seed, workers=True)

    loggers: List[Logger] = [
        hydra.utils.instantiate(logger)
        for logger in cfg.get("loggers", dict()).values()
    ]

    for logger in loggers:
        logger.log_hyperparams(OmegaConf.to_object(cfg))

    model: L.LightningModule = hydra.utils.instantiate(cfg.get("model"))
    datamodule: L.LightningDataModule = hydra.utils.instantiate(cfg.get("data"))
    callbacks: List[L.Callback] = [
        hydra.utils.instantiate(callback) for callback in cfg.get("callbacks").values()
    ]

    trainer: L.Trainer = hydra.utils.instantiate(
        cfg.get("trainer"), callbacks=callbacks, logger=loggers
    )

    trainer.fit(model, datamodule=datamodule, ckpt_path=cfg.ckpt_path)


if __name__ == "__main__":
    main()
