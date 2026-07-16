###
# Author: Kai Li
# Date: 2024-12-30 02:45:46
# Email: lk21@mails.tsinghua.edu.cn
# LastEditTime: 2025-01-21 07:22:15
###
import os
os.environ['CUDA_VISIBLE_DEVICES'] = "0"
import warnings
warnings.filterwarnings("ignore")
import torchaudio

from rich import print
import json
from typing import Any, Dict, List, Optional, Tuple
from tqdm import tqdm
from omegaconf import OmegaConf
import argparse
import pandas as pd
import pytorch_lightning as pl
import scipy as sp
from sympy import im
import torch
import hydra
from pytorch_lightning.strategies.ddp import DDPStrategy
from pytorch_lightning import Callback, LightningDataModule, LightningModule, Trainer
# from pytorch_lightning.loggers import Logger
from omegaconf import DictConfig
import look2hear.system
import look2hear.datas
import look2hear.metrics
import look2hear.models
from look2hear.utils import tensors_to_device
from look2hear.metrics import MetricsTracker
from typing import Callable, List, Optional, Text, Tuple, Union
import numpy as np

def test(cfg: DictConfig) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    root =  "./test"
    datamodule: LightningDataModule = hydra.utils.instantiate(cfg.datas)
    datamodule.setup()
    
    test_datasets = datamodule.data_test
    
    cfg.model.pop("_target_", None)
    model = look2hear.models.TIGER2.from_pretrain(os.path.join(cfg.exp.dir, cfg.exp.name, "best_model.pth"), **cfg.model)
    device = "cuda"
    model.to(device)
    model_device = next(model.parameters()).device
    os.makedirs(os.path.join(cfg.exp.dir, cfg.exp.name, "results/"), exist_ok=True)
    metrics = MetricsTracker(save_file=os.path.join(cfg.exp.dir, cfg.exp.name, "results/")+"metrics.csv")
    length = len(test_datasets)
    with torch.no_grad():
        # 使用 tqdm 包裹数据集的索引范围
        progress_bar = tqdm(range(length), desc="Processing test samples", dynamic_ncols=True)
        for idx in progress_bar:
            # Forward the network on the mixture.
            mix, sources, key = tensors_to_device(test_datasets[idx],
                                                    device=model_device)
            
            ests_out = model(mix.unsqueeze(0))

            if ests_out.dim() == 3:
                ests_out = ests_out.squeeze(0)

            metrics(
                mix=mix, 
                clean=sources, 
                estimate=ests_out, 
                key=key
            )

            if idx % 10 == 0:
                dicts = metrics.update()
                progress_bar.set_postfix({
                    "SDRi": "{:.2f}".format(dicts["sdr_i"]),
                    "SI-SNRi": "{:.2f}".format(dicts["si-snr_i"])
                })

        metrics.final()


if __name__ == "__main__":
    
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--conf_dir",
        default="./config.yaml",
        help="Full path to save best validation model",
    )
    
    args = parser.parse_args()
    cfg = OmegaConf.load(args.conf_dir)
    
    os.makedirs(os.path.join(cfg.exp.dir, cfg.exp.name), exist_ok=True)
    # 保存配置到新的文件
    OmegaConf.save(cfg, os.path.join(cfg.exp.dir, cfg.exp.name, "config.yaml"))
    
    test(cfg)
    