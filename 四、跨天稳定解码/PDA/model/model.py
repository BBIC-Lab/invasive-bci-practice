from model.extractor import vanilla_extractor
from model.hsic import HSIC
from aligner.mmd import MMD_loss
from torch import nn
import torch

class VAE_Disentangler(nn.Module):
    def __init__(self, h_dim, latent_dim, drop_out):
        super(VAE_Disentangler, self).__init__()

        self.h_dim = h_dim
        self.latent_dim = latent_dim
        self.drop_out = drop_out

        # Expectation and std
        self.fc_mu = nn.Sequential(nn.BatchNorm1d(self.h_dim),
                                   nn.Linear(self.h_dim, self.latent_dim),
                                   nn.Dropout(self.drop_out))
        self.fc_std = nn.Sequential(nn.BatchNorm1d(self.h_dim),
                                    nn.Linear(self.h_dim, self.latent_dim),
                                    nn.Dropout(self.drop_out))

    def reparameterize(self, mu, logvar):
        """
        Reparameterization trick to sample from N(mu, var) from
        N(0,1).
        :param mu: (Tensor) Mean of the latent Gaussian [B x D]
        :param logvar: (Tensor) Standard deviation of the latent Gaussian [B x D]
        :return: (Tensor) [B x D]
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return eps * std + mu

    def forward(self, input, train_flag=False):
        mu, log_var = self.fc_mu(input), self.fc_std(input)
        z = self.reparameterize(mu=mu, logvar=log_var) if train_flag else mu
        return z, mu, log_var

class spike_Reconstrcuter(nn.Module):
    def __init__(self, latent_dim, lstm_layer, h_dim, drop_out, input_dim):
        super(spike_Reconstrcuter, self).__init__()

        # Variables
        self.latent_dim = latent_dim
        self.lstm_layer = lstm_layer
        self.h_dim = h_dim
        self.drop_out = drop_out
        self.input_dim = input_dim

        self.decoder = nn.LSTM(input_size=self.latent_dim, hidden_size=self.latent_dim, num_layers=self.lstm_layer, batch_first=True)
        for name, param in self.decoder.named_parameters():
            if len(param.shape) > 1:
                nn.init.xavier_uniform_(param,0.1)
        self.recon_layer = nn.Sequential(nn.BatchNorm1d(self.latent_dim),
                                         nn.Linear(self.latent_dim, self.h_dim),
                                         nn.Dropout(self.drop_out)
                                        )

    def forward(self, input):

        re_sp = self.recon_layer(input)

        return re_sp

class domain_Discriminator(nn.Module):
    def __init__(self, input_dim, hidden_dim, drop_out, output_dim):
        super(domain_Discriminator, self).__init__()

        # Variables
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.drop_out = drop_out
        self.output_dim = output_dim

        self.classifier = nn.Sequential(
            nn.BatchNorm1d(self.input_dim),
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.Dropout(self.drop_out),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.Dropout(self.drop_out),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.output_dim),
            nn.Sigmoid()
        )

        # loss
        self.bce_criterion = nn.BCELoss()

    def forward(self, input):
        label_prob = self.classifier(input)
        return label_prob

class disentangle_VAE_Model(nn.Module):
    def __init__(self, input_dim, low_dim, drop_out, h_dim, lstm_layer, latent_dim, pos_dim,
                 kld_weight_rec, kld_weight_pos, rec_weight, mse_weight=1.0, domain_weight=1.0,
                 kernel_mul=2.0, kernel_num=5):
        super(disentangle_VAE_Model, self).__init__()

        # Variables
        self.input_dim = input_dim
        self.low_dim = low_dim
        self.drop_out = drop_out
        self.h_dim = h_dim
        self.lstm_layer = lstm_layer
        self.latent_dim = latent_dim
        self.pos_dim = pos_dim
        self.kld_weight_rec = kld_weight_rec
        self.kld_weight_pos = kld_weight_pos
        self.rec_weight = rec_weight
        self.mse_weight = mse_weight
        self.domain_weight = domain_weight

        # loss
        self.mse_regression = nn.MSELoss()
        self.ce_classification = nn.CrossEntropyLoss()
        self.poisson_criterion = nn.PoissonNLLLoss(log_input=False)
        self.kld_weight_rec, self.kld_weight_pos = kld_weight_rec, kld_weight_pos
        self.rec_weight = rec_weight

        # Low-D Readin
        self.read_in_src = vanilla_extractor(self.input_dim, self.low_dim, drop_out)
        for name, param in self.read_in_src.named_parameters():
            if len(param.shape) > 1:
                nn.init.xavier_uniform_(param,0.1)

        # Encoder Structure
        self.encoder = nn.LSTM(input_size=self.low_dim, hidden_size=self.h_dim, num_layers=self.lstm_layer, batch_first=True)
        for name, param in self.encoder.named_parameters():
            if len(param.shape) > 1:
                nn.init.xavier_uniform_(param,0.1)

        # VAE Disentangler
        self.behavior_VAE = VAE_Disentangler(h_dim=self.h_dim, latent_dim=self.latent_dim, drop_out=self.drop_out)

        # domain classifiers
        self.domain_classifier = domain_Discriminator(input_dim=int(self.latent_dim/2),
                                                      hidden_dim=int(self.latent_dim/2),
                                                      drop_out=self.drop_out,
                                                      output_dim=1)
        self.behavior_classifier = domain_Discriminator(input_dim=int(self.latent_dim/2),
                                                        hidden_dim=int(self.latent_dim/2),
                                                        drop_out=self.drop_out,
                                                        output_dim=1)
        # MMD
        self.mmd_classifier = MMD_loss(kernel_mul=kernel_mul, kernel_num=kernel_num)

        # cursor position Readout
        self.pos_read_out = nn.Sequential(nn.BatchNorm1d(int(self.latent_dim/2)),
                                          nn.Linear(int(self.latent_dim/2), self.pos_dim),
                                          nn.Dropout(self.drop_out)
                                          )
        self.cla_read_out = nn.Softmax(dim=-1)

        # Reconstruction

        self.domain_Reconstructor_src = spike_Reconstrcuter(latent_dim=self.latent_dim, lstm_layer=self.lstm_layer,
                                                            h_dim=self.h_dim, drop_out=self.drop_out, input_dim=self.input_dim)

        # mutual information estimator
        self.mi_Estimator = HSIC

    def get_z_latent(self, src_x, train_flag=False, dis_flag=True):
        # Readin
        x_low = self.read_in_src(src_x)
        src_hid, (src_hid_final, src_feature) = self.encoder(x_low)

        # lstm final cell state
        x_hid = src_feature[0]

        VAE_Dis = self.behavior_VAE
        # Sampling
        z, mu, log_var = VAE_Dis(x_hid, train_flag)

        # KL divergence: KL(N(mu, std**2)||N(0, 1))
        kld_loss_pos = torch.mean(0.5 * (- log_var + mu ** 2 + log_var.exp() - 1))

        if not dis_flag:
            z = x_hid
        return z, kld_loss_pos, x_hid

    def forward(self, src_x, src_y, src_flag=True, domain_flag=False, train_flag=False, dis_flag=True, cla_flag=False):
        # torch.mul(): element-wise multi
        z, kld_loss_pos, x_hid = self.get_z_latent(src_x, train_flag, dis_flag)

        # Reconstruction
        if dis_flag:
            re_sp = self.domain_Reconstructor_src(z)

        # Readout (behavior)
        pos_latent = z[:, 0:int(self.latent_dim/2)] if dis_flag else z
        # reweight feature dimension

        y_pred = self.pos_read_out(pos_latent)
        if cla_flag:
            y_pred = self.cla_read_out(y_pred)

        # Loss
        if cla_flag:
            src_y_sq = torch.squeeze(src_y)
            mse_loss = self.ce_classification(y_pred, src_y_sq)
        else:
            mse_loss = self.mse_regression(y_pred, src_y)
        rec_loss = self.mse_regression(re_sp, x_hid) if dis_flag else 0

        total_loss = mse_loss + self.rec_weight*rec_loss + self.kld_weight_pos*kld_loss_pos

        return y_pred, mse_loss, total_loss
