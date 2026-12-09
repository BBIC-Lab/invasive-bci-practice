"""PDA：CycleGAN预对齐与潜空间解耦。"""
import numpy as np
import torch
import common as c
from training import Tracker
from config.dataset_config import get_dataset_config_class
from config.hyparams_config import get_hyparams_config_class
import model.model as models
from preprocess.data_loader import monkey_spike_transform, monkey_spike_generator, get_all_input_spike
from gan import Generator, train_aligner
from objectives import train_latent

def make_model():
    dc,hc = get_dataset_config_class('Mihili')(),get_hyparams_config_class('Mihili')()
    model = models.disentangle_VAE_Model(input_dim=96,low_dim=hc.low_dim,drop_out=hc.drop_prob,
        h_dim=hc.h_dim,lstm_layer=hc.lstm_layer,latent_dim=hc.latent_dim,pos_dim=dc.pos_dim,
        kld_weight_rec=dc.kld_weight_rec,kld_weight_pos=dc.kld_weight_pos,
        rec_weight=dc.rec_weight,mse_weight=dc.mse_weight,domain_weight=dc.domain_weight).to(c.DEVICE)
    return model,dc,hc

def alignment_data(seed):
    sx,sy,source_train,_ = c.load_data(c.SOURCE)
    tx,_,_,_ = c.load_data(c.TARGET,labels=False)
    xs,ys = [sx[i] for i in source_train],[sy[i] for i in source_train]
    xt = [tx[i] for i in c.subset(seed)]
    zeros = [np.zeros((len(x),2),dtype=np.float32) for x in xt]
    source,_ = monkey_spike_transform(xs,ys,6)
    target,_ = monkey_spike_transform(xt,zeros,6)
    size = min(256,sum(map(len,target)))
    cfg = c.SETTINGS['methods']['PDA']
    params = dict(loss_type='L1',optim_type='Adam',batch_size=size,D_lr=cfg['D_lr'],G_lr=cfg['G_lr'],
        ID_loss_p=5,cycle_loss_p=5,drop_out_D=.2,drop_out_G=.2)
    return xs,ys,xt,zeros,source,target,params

def prepare_source(directory,smoke=False,subset_seeds=None):
    directory.mkdir(parents=True,exist_ok=True)
    for seed in c.SETTINGS['subset_seeds'] if subset_seeds is None else subset_seeds:
        c.seed_all()
        _,_,_,_,source,target,params = alignment_data(seed)
        maximum = 2 if smoke else c.SETTINGS['methods']['PDA']['gan_updates']
        aligner,state = train_aligner(source,target,params,maximum)
        torch.save(dict(aligner_state_dict=aligner.state_dict(),gan_state=state,params=params,
            trial_indices=c.subset(seed),post_cpu_rng=torch.get_rng_state(),
            post_cuda_rng=torch.cuda.get_rng_state() if c.DEVICE.type == 'cuda' else None,training_seed=c.SEED),directory/f'prealignment_subset_{seed}.pth')
        print('PDA prealignment subset',seed,'updates',maximum,flush=True)

def predict(model,aligner):
    tx,ty,_,test = c.load_data(c.TARGET)
    test_x,test_y = get_all_input_spike([tx[i] for i in test],[ty[i] for i in test],6)
    model.eval(); aligner.eval()
    result = []
    with torch.no_grad():
        for i in range(0,len(test_x),256):
            x = torch.as_tensor(test_x[i:i+256],device=c.DEVICE)
            y = torch.as_tensor(test_y[i:i+256],device=c.DEVICE)
            aligned = aligner(x.reshape(len(x),-1)).reshape(x.shape)
            prediction,_,_ = model(aligned,y,train_flag=False,dis_flag=True)
            result.append(prediction.cpu().numpy())
    return np.concatenate(result)

def train(seed,directory,sources,smoke=False):
    xs,ys,xt,zeros,_,_,params = alignment_data(seed)
    saved = torch.load(sources/'PDA'/f'prealignment_subset_{seed}.pth',map_location='cpu',weights_only=False)
    aligner = Generator(576,576,.2).to(c.DEVICE)
    aligner.load_state_dict(saved['aligner_state_dict']); aligner.eval()
    torch.set_rng_state(saved['post_cpu_rng'])
    if c.DEVICE.type == 'cuda' and saved.get('post_cuda_rng') is not None:
        torch.cuda.set_rng_state(saved['post_cuda_rng'])
    model,dc,hc = make_model()
    cfg = c.SETTINGS['methods']['PDA']
    optimizer = torch.optim.Adam(model.parameters(),lr=cfg['joint_lr'],weight_decay=hc.weight_decay)
    optimizer_ds = torch.optim.Adam(model.domain_classifier.parameters(),lr=cfg['joint_lr'],weight_decay=hc.weight_decay)
    optimizer_br = torch.optim.Adam(model.behavior_classifier.parameters(),lr=cfg['joint_lr'],weight_decay=hc.weight_decay)
    source_gen = monkey_spike_generator(xs,ys,6,params['batch_size'],is_shuffle=False)
    target_gen = monkey_spike_generator(xt,zeros,6,params['batch_size'],is_shuffle=False)
    maximum = 2 if smoke else cfg['updates']
    tracker = Tracker(directory,dict(method='PDA',subset_seed=seed,trial_indices=c.subset(seed),
        maximum_updates=maximum,gan_updates=saved['gan_state']['steps'],joint_lr=cfg['joint_lr'],
        domain_constraint=cfg['domain_constraint'],smoke=smoke),
        lambda: predict(model,aligner),lambda: dict(model_state_dict=model.state_dict(),aligner_state_dict=aligner.state_dict()))
    step = 0
    while step < maximum:
        model.train()
        x,y,_ = next(source_gen); target,_,_ = next(target_gen)
        if len(x) != len(target):
            continue
        x,y,target = [torch.as_tensor(v,device=c.DEVICE) for v in [x,y,target]]
        with torch.no_grad():
            aligned = aligner(target.reshape(len(target),-1)).reshape(target.shape)
        train_latent(model,x,y,aligned,dc.grl_weight,
            optimizer,optimizer_ds,optimizer_br,domain_constraint=cfg['domain_constraint'])
        step += 1
    return tracker.finish(step)

def evaluate(saved):
    model,_,_ = make_model()
    model.load_state_dict(saved['model_state_dict'])
    aligner = Generator(576,576,.2).to(c.DEVICE)
    aligner.load_state_dict(saved['aligner_state_dict'])
    return predict(model,aligner)
