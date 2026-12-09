"""NoMAD源模型训练与输入对齐。"""
import numpy as np
import torch
import common as c
from training import Tracker
from helpers import new_model, padded, masked_forward, infer, kl_valid, update

def prepare_source(directory, smoke=False):
    directory.mkdir(parents=True, exist_ok=True)
    sx, sy, indices, _ = c.load_data(c.SOURCE)
    x, y, mask = padded([sx[i] for i in indices], [sy[i] for i in indices])
    model = new_model()
    cfg = c.SETTINGS['methods']['NoMAD']
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['source_lr'])
    epochs = 2 if smoke else cfg['source_epochs']
    size = cfg['batch_size']
    for epoch in range(1, epochs+1):
        model.train()
        order = torch.randperm(len(x), device=c.DEVICE)
        for start in range(0,len(order),size):
            ids = order[start:start+size]
            factors, reconstruction = masked_forward(model,x[ids],mask[ids],True)
            loss = reconstruction + model.beh_loss(model.behavior_read_out(factors[mask[ids]]),y[ids][mask[ids]])
            update(loss,optimizer)
        if epoch == 1 or epoch % 50 == 0 or epoch == epochs:
            print('NoMAD source epoch',epoch,flush=True)
    torch.save(dict(model_state_dict=model.state_dict(), source_epochs=epochs,
        source_lr=cfg['source_lr'], training_seed=c.SEED),directory/'source_model.pth')
    torch.save(dict(cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state() if c.DEVICE.type == 'cuda' else None,
        training_seed=c.SEED),directory/'alignment_rng.pth')
    factors = infer(model,x,True).detach()
    features = [factors[j,:len(sx[i])].cpu().numpy() for j,i in enumerate(indices)]
    c.fit_ridge_trials(features,[sy[i] for i in indices],directory)

def predict(model, decoder):
    tx, _, _, test = c.load_data(c.TARGET,labels=False)
    test_x, _, _ = padded([tx[i] for i in test])
    factors = infer(model,test_x,False).cpu().numpy()
    result = []
    for j,i in enumerate(test):
        features, _ = c.windows([factors[j,:len(tx[i])]])
        result.append((np.c_[np.ones(len(features)), features] @ decoder)[2:])
    return np.concatenate(result)

def train(seed, directory, sources, smoke=False):
    sx, _, source_train, _ = c.load_data(c.SOURCE,labels=False)
    tx, _, _, _ = c.load_data(c.TARGET,labels=False)
    source_x, _, source_mask = padded([sx[i] for i in source_train])
    target_x, _, target_mask = padded([tx[i] for i in c.subset(seed)])
    model = new_model()
    source_path = sources/'NoMAD/source_model.pth'
    model.load_state_dict(torch.load(source_path,map_location=c.DEVICE,weights_only=False)['model_state_dict'])
    decoder = np.load(sources/'NoMAD/source_decoder.npy')
    source_factors = infer(model,source_x,True).detach()
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.alignment_network.parameters():
        p.requires_grad_(True)
    cfg = c.SETTINGS['methods']['NoMAD']
    maximum = 2 if smoke else cfg['updates']
    optimizer = torch.optim.Adam(model.alignment_network.parameters(),lr=cfg['alignment_lr'])
    tracker = Tracker(directory,dict(method='NoMAD',subset_seed=seed,trial_indices=c.subset(seed),
        maximum_updates=maximum,alignment_lr=cfg['alignment_lr'],smoke=smoke),
        lambda: predict(model,decoder),lambda: dict(model_state_dict=model.state_dict(),decoder=decoder))
    rng = torch.load(sources/'NoMAD/alignment_rng.pth',map_location='cpu',weights_only=False)
    torch.set_rng_state(rng['cpu_rng'])
    if c.DEVICE.type == 'cuda' and rng.get('cuda_rng') is not None:
        torch.cuda.set_rng_state(rng['cuda_rng'])
    size = cfg['batch_size']
    step = 0
    while step < maximum:
        model.eval()
        order = torch.randperm(len(target_x),device=c.DEVICE)
        for start in range(0,len(order),size):
            ids = order[start:start+size]
            factors,reconstruction = masked_forward(model,target_x[ids],target_mask[ids],False)
            divergence = kl_valid(factors,target_mask[ids],source_factors,source_mask)
            update(reconstruction+divergence,optimizer)
            step += 1
            if step == maximum:
                break
    return tracker.finish(step)

def evaluate(saved):
    model = new_model()
    model.load_state_dict(saved['model_state_dict'])
    return predict(model,saved['decoder'])
