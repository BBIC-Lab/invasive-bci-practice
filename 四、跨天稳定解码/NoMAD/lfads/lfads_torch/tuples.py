from collections import namedtuple

# 输入数据格式
SessionBatch = namedtuple(
    "SessionBatch",
    [
        "encod_data",
        "recon_data",
        # 外部输入，可以为空
        "ext_input",
        # output的ground truth
        "truth",
        "sv_mask",
    ],
)

SessionOutput = namedtuple(
    "SessionOutput",
    [
        "output_params",
        "factors",
        "ic_mean",
        "ic_std",
        "co_means",
        "co_stds",
        "gen_states",
        "gen_init",
        "gen_inputs",
        "con_states",
    ],
)
