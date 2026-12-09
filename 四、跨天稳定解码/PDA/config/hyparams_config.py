def get_hyparams_config_class(dataset_name):
    if dataset_name not in globals():
        raise NotImplementedError("Dataset not found: {}".format(dataset_name))
    return globals()[dataset_name]

class Mihili:
    def __init__(self):
        super(Mihili, self).__init__()
        self.drop_prob = 0.01
        self.h_dim = 32
        self.low_dim = 60
        self.latent_dim = 64
        self.lstm_layer = 1
        self.weight_decay = 5e-7
