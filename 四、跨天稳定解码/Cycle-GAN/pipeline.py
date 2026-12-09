"""CycleGAN源域解码与跨天适配。"""
from pathlib import Path
import numpy as np
import torch
import common as c
from training import Tracker
from gan import Generator, train_aligner

def prepare_source(directory, smoke=False):
    directory.mkdir(parents=True, exist_ok=True)
    sx, sy, train, _ = c.load_data(c.SOURCE,dtype=np.float64)
    decoder = c.fit_ridge_trials([sx[i] for i in train], [sy[i] for i in train], directory, window_dtype=np.float64)
    return decoder

def predict(net, decoder, device):
    tx, _, _, test = c.load_data(c.TARGET, labels=False)
    net.eval()
    result = []
    with torch.no_grad():
        for i in test:
            aligned = net(torch.as_tensor(tx[i], device=device)).cpu().numpy()
            windows, _ = c.windows([aligned])
            result.append((np.c_[np.ones(len(windows)), windows] @ decoder)[2:])
    return np.concatenate(result)

def train(seed, directory, sources, smoke=False):
    device = c.DEVICE
    sx, _, source_train, _ = c.load_data(c.SOURCE, labels=False)
    tx, _, _, _ = c.load_data(c.TARGET, labels=False)
    decoder = np.load(sources / 'CycleGAN/source_decoder.npy')
    source = [sx[i] for i in source_train]
    target = [tx[i] for i in c.subset(seed)]
    cfg = c.SETTINGS['methods']['CycleGAN']
    maximum = 2 if smoke else cfg['updates']
    params = dict(loss_type='L1', optim_type='Adam', batch_size=cfg['batch_size'],
        D_lr=cfg['D_lr'], G_lr=cfg['G_lr'], ID_loss_p=5, cycle_loss_p=5,
        drop_out_D=.2, drop_out_G=.2)
    net = None
    config = dict(method='CycleGAN', subset_seed=seed, trial_indices=c.subset(seed),
        maximum_updates=maximum, training_parameters=params, smoke=smoke)
    tracker = Tracker(directory, config, lambda: predict(net, decoder, device),
                      lambda: dict(aligner_state_dict=net.state_dict(), decoder=decoder))
    net, state = train_aligner(source, target, params, maximum)
    return tracker.finish(state['steps'], gan_optimizer_updates=state['steps'])

def evaluate(saved):
    net = Generator(96,96,.2).to(c.DEVICE)
    net.load_state_dict(saved['aligner_state_dict'])
    return predict(net, saved['decoder'], c.DEVICE)
