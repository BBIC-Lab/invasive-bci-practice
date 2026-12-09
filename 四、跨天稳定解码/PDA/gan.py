"""CycleGAN网络与固定步数预对齐。"""

import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader

class Generator(nn.Module):
    def __init__(self, input_dim, hidden_dim, drop_out):
        """
        input_dim: the number of input channels.
        hidden_dim: the number of neurons in the hidden layer.
        drop_out: drop-out rate.
        """
        super(Generator, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.drop_out = drop_out
        self.model = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.Dropout(self.drop_out),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.Dropout(self.drop_out),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.input_dim),
            nn.ReLU()
        )

    def forward(self, input):
        """
        input: spike firing rate data
        x: transformed spike firing rate data
        """
        x = self.model(input)
        return x

class Discriminator(nn.Module):
    def __init__(self, input_dim, hidden_dim, drop_out):
        """
        input_dim: the number of input channels.
        hidden_dim: the number of neurons in the hidden layer.
        drop_out: drop-out rate.
        """
        super(Discriminator, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.drop_out = drop_out
        self.model = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.Dropout(self.drop_out),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.Dropout(self.drop_out),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, 1)
        )

    def forward(self, input):
        """
        input: spike firing rate data
        return: a label indicating if the input data is real or fake
        """
        label = self.model(input)
        return label

def train_aligner(x1, x2, training_params, maximum, callback=None):
    steps = 0
    D_params = G_params = {'hidden_dim': 576}
    epochs = maximum
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    D_hidden_dim = D_params['hidden_dim']
    G_hidden_dim = G_params['hidden_dim']
    loss_type = training_params['loss_type']
    optim_type = training_params['optim_type']
    batch_size = training_params['batch_size']
    D_lr = training_params['D_lr']
    G_lr = training_params['G_lr']
    ID_loss_p = training_params['ID_loss_p']
    cycle_loss_p = training_params['cycle_loss_p']
    drop_out_D = training_params['drop_out_D']
    drop_out_G = training_params['drop_out_G']
    x_dim = int(x1[0].shape[-2] * x1[0].shape[-1])
    generator1, generator2 = (Generator(x_dim, G_hidden_dim, drop_out_G), Generator(x_dim, G_hidden_dim, drop_out_G))
    discriminator1, discriminator2 = (Discriminator(x_dim, D_hidden_dim, drop_out_D), Discriminator(x_dim, D_hidden_dim, drop_out_D))
    (generator1.to(device), generator2.to(device))
    (discriminator1.to(device), discriminator2.to(device))
    if loss_type == 'L1':
        criterion_GAN = torch.nn.MSELoss()
        criterion_cycle = torch.nn.L1Loss()
        criterion_identity = torch.nn.L1Loss()
    elif loss_type == 'MSE':
        criterion_GAN = torch.nn.MSELoss()
        criterion_cycle = torch.nn.MSELoss()
        criterion_identity = torch.nn.MSELoss()
    if optim_type == 'SGD':
        gen1_optim = optim.SGD(generator1.parameters(), lr=G_lr, momentum=0.9)
        gen2_optim = optim.SGD(generator2.parameters(), lr=G_lr, momentum=0.9)
        dis1_optim = optim.SGD(discriminator1.parameters(), lr=D_lr, momentum=0.9)
        dis2_optim = optim.SGD(discriminator2.parameters(), lr=D_lr, momentum=0.9)
    elif optim_type == 'Adam':
        gen1_optim = optim.Adam(generator1.parameters(), lr=G_lr)
        gen2_optim = optim.Adam(generator2.parameters(), lr=G_lr)
        dis1_optim = optim.Adam(discriminator1.parameters(), lr=D_lr)
        dis2_optim = optim.Adam(discriminator2.parameters(), lr=D_lr)
    elif optim_type == 'RMSProp':
        gen1_optim = optim.RMSprop(generator1.parameters(), lr=G_lr)
        gen2_optim = optim.RMSprop(generator2.parameters(), lr=G_lr)
        dis1_optim = optim.RMSprop(discriminator1.parameters(), lr=D_lr)
        dis2_optim = optim.RMSprop(discriminator2.parameters(), lr=D_lr)
    x2_train = x2
    x1, x2_train = ([np.reshape(x1_trial, (x1_trial.shape[0], -1)) for x1_trial in x1], [np.reshape(x2_train_trial, (x2_train_trial.shape[0], -1)) for x2_train_trial in x2_train])
    x1, x2_train = (np.concatenate(x1), np.concatenate(x2_train))
    loader1 = DataLoader(torch.utils.data.TensorDataset(torch.Tensor(x1).to(device)), batch_size=batch_size, shuffle=True)
    loader2 = DataLoader(torch.utils.data.TensorDataset(torch.Tensor(x2_train).to(device)), batch_size=batch_size, shuffle=True)
    generator1.train()
    generator2.train()
    discriminator1.train()
    discriminator2.train()
    loss_delta, loss_base = (0.003, 0.25)
    epoch_cnt, epoch_limit = (0, 30 * max(len(loader1), len(loader2)))
    for epoch in range(epochs):
        for batch_idx, (data1_, data2_) in enumerate(zip(loader1, loader2)):
            data1, data2 = (data1_[0], data2_[0])
            if data1.__len__() != data2.__len__():
                continue
            target_real = torch.ones((data1.shape[0], 1), requires_grad=False).type('torch.FloatTensor')
            target_fake = torch.zeros((data1.shape[0], 1), requires_grad=False).type('torch.FloatTensor')
            target_real, target_fake = (target_real.to(device), target_fake.to(device))
            gen1_optim.zero_grad()
            gen2_optim.zero_grad()
            same2 = generator1(data2)
            loss_identity2 = criterion_identity(same2, data2) * ID_loss_p
            same1 = generator2(data1)
            loss_identity1 = criterion_identity(same1, data1) * ID_loss_p
            fake2 = generator1(data1)
            pred_fake = discriminator2(fake2)
            loss_GAN2 = criterion_GAN(pred_fake, target_real)
            fake1 = generator2(data2)
            pred_fake = discriminator1(fake1)
            loss_GAN1 = criterion_GAN(pred_fake, target_real)
            recovered1 = generator2(fake2)
            loss_cycle_121 = criterion_cycle(recovered1, data1) * cycle_loss_p
            recovered2 = generator1(fake1)
            loss_cycle_212 = criterion_cycle(recovered2, data2) * cycle_loss_p
            loss_G = loss_identity1 + loss_identity2 + loss_GAN1 + loss_GAN2 + loss_cycle_121 + loss_cycle_212
            loss_G.backward()
            gen1_optim.step()
            gen2_optim.step()
            dis1_optim.zero_grad()
            pred_real = discriminator1(data1)
            loss_D_real = criterion_GAN(pred_real, target_real)
            pred_fake = discriminator1(generator2(data2).detach())
            loss_D_fake = criterion_GAN(pred_fake, target_fake)
            loss_D1 = (loss_D_real + loss_D_fake) / 2
            loss_D1.backward()
            dis1_optim.step()
            dis2_optim.zero_grad()
            pred_real = discriminator2(data2)
            loss_D_real = criterion_GAN(pred_real, target_real)
            pred_fake = discriminator2(generator1(data1).detach())
            loss_D_fake = criterion_GAN(pred_fake, target_fake)
            loss_D2 = (loss_D_real + loss_D_fake) / 2
            loss_D2.backward()
            dis2_optim.step()
            steps += 1
            if callback is not None:
                callback(generator2, steps, epoch + 1)
            if steps >= maximum:
                return (generator2.eval(), {'steps': steps, 'epochs': epoch + 1})
    raise RuntimeError('No complete training batches')
