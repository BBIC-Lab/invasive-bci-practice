"""真实trial的补齐、有效位置损失和高斯统计。"""
import common as c
import numpy as np
import torch
from model.model import NoMAD
from lfads.lfads_torch.tuples import SessionBatch
device = c.DEVICE

def new_model():
    return NoMAD(input_dim=96, low_dim=72, drop_out=.001, factor_dim=16, pos_dim=2,
        config_path='../lfads/configs/test_NoMAD_Mihili.yaml', overrides={'seed': c.SEED}).to(device)

def padded(xs, ys=None):
    x = torch.zeros(len(xs), 45, 96, device=device)
    y = torch.zeros(len(xs), 45, 2, device=device) if ys is not None else None
    mask = torch.zeros(len(xs), 45, device=device, dtype=torch.bool)
    for i, array in enumerate(xs):
        x[i, :len(array)] = torch.as_tensor(array, device=device)
        mask[i, :len(array)] = True
        if ys is not None:
            y[i, :len(array)] = torch.as_tensor(ys[i], device=device)
    return x, y, mask

def batch(x):
    return SessionBatch(encod_data=x, recon_data=x,
        ext_input=x.new_zeros(len(x), 45, 0), truth=x.new_zeros(len(x), 0, 0),
        sv_mask=x.new_zeros(len(x), 0, 0))

def masked_forward(model, x, mask, source_flag):
    # 重建损失只统计trial内的有效时间点。
    stack = model.lfads.train_aug_stack if model.training else model.lfads.infer_aug_stack
    b = stack.process_batch(batch(x))
    output = model.lfads.forward({0: b}, sample_posteriors=model.training,
                                  output_means=False, source_flag=source_flag)[0]
    losses = model.lfads.recon[0].compute_loss(b.recon_data, output.output_params)
    losses = stack.process_losses(losses, b, model.lfads.log, 'train' if model.training else 'valid')
    reconstruction = (losses * mask[:, :, None]).sum() / (mask.sum() * x.shape[-1])
    return output.factors, reconstruction

def infer(model, x, source_flag):
    model.eval()
    with torch.no_grad():
        output = model.lfads.forward({0: batch(x)}, sample_posteriors=False,
                                    output_means=False, source_flag=source_flag)[0]
    return output.factors

def kl_valid(target, target_mask, source, source_mask):
    # 实际短 trial 的尾部可能不足16个样本；对角稳定项保证协方差可逆。
    terms = []
    eye = torch.eye(16, device=device, dtype=torch.float64)
    for t in range(45):
        a, b = target[target_mask[:, t], t].double(), source[source_mask[:, t], t].double()
        if min(len(a), len(b)) < 5:
            continue
        am, bm = a.mean(0), b.mean(0)
        ac, bc = a-am, b-bm
        av = ac.T @ ac / (len(a)-1) + .0001*eye
        bv = bc.T @ bc / (len(b)-1) + .0001*eye
        diff = (bm-am).unsqueeze(1)
        term = .5*(torch.trace(torch.linalg.solve(bv, av)) +
            torch.linalg.slogdet(bv)[1]-torch.linalg.slogdet(av)[1] +
            (diff.T @ torch.linalg.solve(bv, diff)).squeeze() - 16)
        terms.append(term)
    return torch.stack(terms).mean().float()

def update(loss, optimizer):
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
