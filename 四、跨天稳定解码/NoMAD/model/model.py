import torch
import logging, warnings

import pytorch_lightning as pl
import hydra

from torch import nn
from hydra.utils import instantiate
from pathlib import Path
from typing import Dict, Tuple

from lfads.lfads_torch.model import LFADS
from lfads.lfads_torch.modules.readin_readout import FanInLinear
from lfads.lfads_torch.tuples import SessionBatch, SessionOutput
from lfads.lfads_torch.utils import flatten

class NoMAD(nn.Module):
    def __init__(
        self,
        input_dim,
        low_dim,
        drop_out,
        factor_dim,
        pos_dim,
        config_path='',
        overrides: dict = {},
    ):
        super(NoMAD, self).__init__()
        self.input_dim = input_dim
        self.low_dim = low_dim
        self.drop_out = drop_out
        self.factor_dim = factor_dim
        self.pos_dim = pos_dim

        # behavior Read-out networks
        self.behavior_read_out = nn.Sequential(
            nn.BatchNorm1d(self.factor_dim),
            nn.Linear(self.factor_dim, self.pos_dim),
            nn.Dropout(self.drop_out),
        )

        self.config_path = config_path
        self.config = self.set_lfads_config(
            config_path=config_path,
            overrides=overrides,
        )

        # lfads (including lfads model)
        self.lfads = instantiate(self.config.model, _convert_="all")
        self.beh_loss = nn.MSELoss()

        # 线性对齐层，权重初始化为单位矩阵，偏置初始化为零。
        self.alignment_network = nn.Sequential(
            nn.Linear(low_dim, low_dim),
        )

        def init_weights(m):
            if type(m) == nn.Linear:
                torch.nn.init.eye_(m.weight)
                m.bias.data.fill_(0.0)
            return

        self.alignment_network.apply(init_weights)

        self.lfads.set_alignment_network(self.alignment_network)

    def set_lfads_config(
        self,
        config_path,
        overrides,
    ):
        config_path = Path(config_path)
        overrides = [f"{k}={v}" for k, v in flatten(overrides).items()]
        with hydra.initialize(
            config_path=str(config_path.parent),
            job_name="run_model",
            version_base="1.1",
        ):
            config = hydra.compose(config_name=config_path.name, overrides=overrides)

         # Avoid flooding the console with output during multi-model runs
        if config.ignore_warnings:
            logging.getLogger("pytorch_lightning").setLevel(logging.WARNING)
            warnings.filterwarnings("ignore")

        # Set seed for random number generators in pytorch, numpy and python.random
        if config.get("seed") is not None:
            pl.seed_everything(config.seed, workers=True)

        return config

    def _compute_kl_divergence(self, src_samples, tgt_samples):
        """
        Compute KL divergence between two multivariate Gaussian distributions.
        """
        # Initialize KL divergence
        kl_div = 0.0

        if src_samples.shape[0] < 5 or tgt_samples.shape[0] < 5:
            return torch.tensor([0.0]).to(src_samples.device)

        # Loop over time steps
        for t in range(src_samples.shape[1]):
            # Compute means
            src_means = torch.mean(src_samples[:, t, :], dim=0)
            tgt_means = torch.mean(tgt_samples[:, t, :], dim=0)

            # Compute covariance matrices
            src_covariance = self._compute_covariance(src_samples[:, t, :])
            tgt_covariance = self._compute_covariance(tgt_samples[:, t, :])

            matrix_inv = torch.inverse(tgt_covariance)
            trace_term = torch.trace(torch.matmul(matrix_inv, src_covariance))
            log_det_term = torch.logdet(tgt_covariance) - torch.logdet(src_covariance)
            mean_diff_term = (tgt_means - src_means).unsqueeze(-1)
            mean_term = torch.matmul(torch.matmul(mean_diff_term.transpose(-2, -1), matrix_inv), mean_diff_term).squeeze(-1)

            kl_div += 0.5 * (trace_term + log_det_term + mean_term - src_means.shape[0])

        # Average over time steps
        kl_div /= src_samples.shape[1]

        return kl_div

    def _compute_covariance(self, samples):
        """
        Compute covariance matrix of samples.
        """
        samples_mean = samples.mean(dim=0)
        samples_centered = samples - samples_mean
        covariance = samples_centered.t().mm(samples_centered) / (samples.shape[0] - 1)
        return covariance

    def _get_mse_loss(self):
        return self.mse_loss

    def forward(
        self,
        batch: Dict[int, Tuple[SessionBatch, Tuple[torch.Tensor]]]=None,
        y_batch: Dict[int, torch.Tensor]=None,
        source_flag: bool=False,
        test_flag: bool=False,
        source_factors: Dict[int, torch.Tensor]=None,
    ) -> (SessionOutput, torch.Tensor):

        stage = "train" if self.training else "valid"
        output_dict, total_loss = self.lfads._compute_loss(batch=batch, stage=stage, source_flag=source_flag)
        sessions = sorted(output_dict.keys())

        y_pred = None
        if source_flag:
            # compute src behavior read-out
            sessions_y = sorted(y_batch.keys())
            for s, s_y in zip(sessions, sessions_y):
                output_reshape = torch.reshape(output_dict[s].factors, (-1, self.factor_dim))
                y_pred = self.behavior_read_out(output_reshape)
                mse_loss = self.beh_loss(y_pred, torch.reshape(y_batch[s_y], (-1, self.pos_dim)))
                total_loss += mse_loss
                self.mse_loss = mse_loss
        elif not test_flag:
            for s in sessions:
                output_reshape = torch.reshape(output_dict[s].factors, (-1, self.factor_dim))
                y_pred = self.behavior_read_out(output_reshape)

            # compute target KL Divergence
            kl_div_session = 0
            for s in sessions:
                kl_div_session += self._compute_kl_divergence(output_dict[s].factors, source_factors)
            total_loss += kl_div_session[0]

        return output_dict, total_loss, y_pred
