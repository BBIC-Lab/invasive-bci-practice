"""FDA源模型训练与跨天适配。"""
import numpy as np
import torch
import common as c
from training import Tracker
import runtime as r

def prepare_source(directory, smoke=False):
    directory.mkdir(parents=True,exist_ok=True)
    device,factory,transport,_,_ = r.bootstrap()
    data = r.Data(device)
    c.seed_all()
    model = factory()
    cfg = c.SETTINGS['methods']['FDA']
    condition = model.dynamic_embedder.transformer_model
    optimizer = torch.optim.Adam(condition.parameters(),lr=.002,weight_decay=1e-5)
    conditional_steps = 2 if smoke else cfg['conditional_steps']
    flow_steps = 2 if smoke else cfg['source_flow_steps']
    for step in range(1,conditional_steps+1):
        model.train()
        x,y = data.source_batches[(step-1)%len(data.source_batches)]
        _,features = condition(x.transpose(-2,-1),x_mark_enc=None)
        with torch.no_grad():
            destination = condition.linear_encoder(y)
        loss = torch.nn.functional.mse_loss(features,destination)
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    optimizer = torch.optim.Adam(model.parameters(),lr=cfg['source_lr'],weight_decay=1e-5)
    for step in range(1,flow_steps+1):
        model.train()
        x,y = data.source_batches[(conditional_steps+step-1)%len(data.source_batches)]
        n = len(x)-len(x)%2
        x,y = x[:n],y[:n]
        with torch.no_grad():
            destination = model.linear_encoder(y).unsqueeze(1)
        loss = transport.training_losses(model,destination,dict(y=x))['loss'].mean()
        optimizer.zero_grad(); loss.backward(); optimizer.step()
        if step == 1 or step % 250 == 0 or step == flow_steps:
            print('FDA source flow step',step,flush=True)
    torch.save(dict(model_state_dict=model.state_dict(),source_kind='raw',flow_steps=flow_steps,
        conditional_steps=conditional_steps,source_lr=cfg['source_lr'],training_seed=c.SEED),directory/'source_model.pth')

def train(seed,directory,sources,smoke=False):
    device,factory,_,sample,mmd = r.bootstrap()
    data = r.Data(device)
    tx,_,_,_ = c.load_data(c.TARGET,labels=False)
    data.target_x,_ = r.tokens([tx[i] for i in c.subset(seed)],None,device)
    model = factory()
    source_path = sources/'FDA/source_model.pth'
    checkpoint = torch.load(source_path,map_location=device,weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    for p in model.parameters():
        p.requires_grad_(False)
    parameters = list(model.dynamic_embedder.transformer_model.parameters())
    for p in parameters:
        p.requires_grad_(True)
    cfg = c.SETTINGS['methods']['FDA']
    optimizer = torch.optim.Adam(parameters,lr=cfg['alignment_lr'],weight_decay=1e-5)
    c.seed_all()
    size = cfg['batch_size']
    def batches(x):
        while True:
            order = (torch.arange(len(x),device=device) if cfg['ordering']=='cyclic'
                     else torch.randperm(len(x),device=device))
            for start in range(0,len(x),size):
                yield x[order[start:start+size]]
    source_batches,target_batches = batches(data.source_x),batches(data.target_x)
    maximum = 2 if smoke else cfg['updates']
    tracker = Tracker(directory,dict(method='FDA',subset_seed=seed,trial_indices=c.subset(seed),
        maximum_updates=maximum,alignment_lr=cfg['alignment_lr'],batch_size=size,smoke=smoke),
        lambda: data.predict(model,sample,'target_test'),lambda: dict(model_state_dict=model.state_dict()))
    for step in range(1,maximum+1):
        model.train()
        source,target = next(source_batches),next(target_batches)
        n = min(len(source),len(target))
        noise = torch.randn(n,1,32,device=device)
        target_latent = sample(noise,model.forward,y=target[:n])[-1].squeeze(1)
        source_latent = sample(noise,model.forward,y=source[:n])[-1].squeeze(1)
        loss = mmd(source_latent,target_latent)
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    return tracker.finish(step, source_flow_steps=checkpoint['flow_steps'])

def evaluate(saved):
    device,factory,_,sample,_ = r.bootstrap()
    data = r.Data(device)
    model = factory()
    model.load_state_dict(saved['model_state_dict'])
    return data.predict(model,sample,'target_test')
