"""FDA模型构建与Mihili数据加载。"""
import common as c
import numpy as np
import torch

def bootstrap():
    from config.model_config import ModelConfig
    from flow.models.SiT_models import SiT
    from flow.transport.transport import create_transport, Sampler
    from align.mmd import MMD_loss
    device = c.DEVICE
    def make_model():
        config = ModelConfig(seq_len=96,enc_in=5,d_model=32,e_layers=2,
            n_heads=8,d_ff=512,dropout=.1,d_pos=2)
        return SiT(in_channels=96,window_size=5,hidden_size=32,out_dim=2,
            depth=4,num_heads=8,mlp_ratio=2.,model_config=config,invert_flag=True).to(device)
    transport = create_transport(path_type='Linear',prediction='velocity',
        loss_weight=None,train_eps=None,sample_eps=.1)
    sample = Sampler(transport).sample_ode(num_steps=2,sampling_method='euler')
    cfg = c.SETTINGS['methods']['FDA']
    return device,make_model,transport,sample,MMD_loss(kernel_mul=cfg['kernel_mul'],kernel_num=cfg['kernel_num'])


def tokens(xs,ys,device):
    inputs=np.stack([x[t-4:t+1] for x in xs for t in range(4,len(x))])
    labels=np.concatenate([y[4:] for y in ys]) if ys is not None else None
    return (torch.as_tensor(inputs,device=device),
        torch.as_tensor(labels,device=device) if labels is not None else None)


class Data:
    def __init__(self,device):
        sx,sy,source_train,_=c.load_data(c.SOURCE)
        tx,_,target_train,target_test=c.load_data(c.TARGET,labels=False)
        self.source_x,self.source_y=tokens([sx[i] for i in source_train],[sy[i] for i in source_train],device)
        self.target_x,_=tokens([tx[i] for i in target_train],None,device)
        self.source_batches=[(self.source_x[i:i+256],self.source_y[i:i+256])
            for i in range(0,len(self.source_x),256)]
        inputs,_=tokens([tx[i] for i in target_test],None,device)
        counts=[len(tx[i])-4 for i in target_test]
        noise=torch.randn(len(inputs),1,32,device=device,
            generator=torch.Generator(device=device).manual_seed(0))
        self.sets={'target_test':(inputs,counts,noise)}

    def predict(self,model,sample,split):
        model.eval()
        inputs,counts,noise=self.sets[split]
        with torch.no_grad():
            latent=sample(noise,model.forward,y=inputs)[-1].squeeze(1)
            decoder=torch.linalg.pinv(model.linear_encoder.weight.T)
            output=((latent-model.linear_encoder.bias)@decoder).cpu().numpy()
        parts,offset=[],0
        for count in counts:
            parts.append(output[offset+1:offset+count])
            offset+=count
        prediction=np.concatenate(parts).astype(np.float64)
        return prediction

