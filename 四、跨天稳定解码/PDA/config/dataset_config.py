def get_dataset_config_class(dataset_name):
    if dataset_name not in globals():
        raise NotImplementedError("Dataset not found: {}".format(dataset_name))
    return globals()[dataset_name]

class Mihili:
    def __init__(self):
        super(Mihili, self).__init__()
        self.input_dim = 96
        self.pos_dim = 2
        self.window_size = 6

        self.batch_size = 256

        self.kld_weight_rec = 1e-3
        self.kld_weight_pos = 1e-3
        self.rec_weight = 0.5

        self.mse_weight = 1
        self.domain_weight = 1

        self.grl_weight = 1e-2
        self.hsic_weight = 0
