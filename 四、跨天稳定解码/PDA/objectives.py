"""潜空间对抗目标与域特异性约束。"""
def squared_discriminator(source, target):
    return (source - 1).square().mean() + target.square().mean()

def squared_feature(source, target):
    # 论文式(5)、式(7)中的source与target目标均为1。
    return (source - 1).square().mean() + (target - 1).square().mean()

def train_latent(model, src_x, src_y, tgt_x, grl_weight,
                 optimizer_VAE, optimizer_ds, optimizer_br, domain_constraint=False):
    classifiers = [*model.domain_classifier.parameters(), *model.behavior_classifier.parameters()]
    for parameter in classifiers:
        parameter.requires_grad_(True)
    z_src, kl_src, hidden_src = model.get_z_latent(src_x, True, True)
    z_tgt, kl_tgt, hidden_tgt = model.get_z_latent(tgt_x, True, True)
    half = z_src.shape[1] // 2
    br_src, ds_src = z_src[:, :half], z_src[:, half:]
    br_tgt, ds_tgt = z_tgt[:, :half], z_tgt[:, half:]

    # 分类器更新：两种子空间均detach，编码器不会累积随后被清掉的梯度。
    score_ds_src = model.domain_classifier(ds_src.detach())
    score_br_src = model.behavior_classifier(br_src.detach())
    score_ds_tgt = model.domain_classifier(ds_tgt.detach())
    score_br_tgt = model.behavior_classifier(br_tgt.detach())
    loss_ds_discriminator = squared_discriminator(score_ds_src, score_ds_tgt)
    loss_br_discriminator = squared_discriminator(score_br_src, score_br_tgt)
    optimizer_ds.zero_grad(set_to_none=True)
    loss_ds_discriminator.backward()
    optimizer_ds.step()
    optimizer_br.zero_grad(set_to_none=True)
    loss_br_discriminator.backward()
    optimizer_br.step()

    optimizer_VAE.zero_grad(set_to_none=True)
    # 联合优化源域速度预测、两域重建和KL项。
    behavior = model.pos_read_out(br_src)
    supervised = model.mse_regression(behavior, src_y)
    source_reconstruction = model.mse_regression(model.domain_Reconstructor_src(z_src), hidden_src)
    target_reconstruction = model.mse_regression(model.domain_Reconstructor_src(z_tgt), hidden_tgt)
    base = (model.mse_weight * supervised
            + model.rec_weight * (source_reconstruction + target_reconstruction)
            + model.kld_weight_pos * kl_src + model.kld_weight_rec * kl_tgt)
    for parameter in classifiers:
        parameter.requires_grad_(False)
    # 冻结分类器参数，保留经过它们流向编码器的梯度。
    br_source = model.behavior_classifier(br_src)
    br_target = model.behavior_classifier(br_tgt)
    ds_source = model.domain_classifier(ds_src)
    ds_target = model.domain_classifier(ds_tgt)
    alignment = squared_feature(br_source, br_target)
    specificity = squared_feature(ds_source, ds_target)
    total = base + grl_weight * alignment
    if domain_constraint:
        # 论文III-C：最小化Lvae + lambda_y Ly + lambda_b Lbg - lambda_o Log。
        total = total - model.domain_weight * specificity
    total.backward()
    optimizer_VAE.step()
    return dict(total=total.detach(), supervised=supervised.detach(),
        reconstruction_source=source_reconstruction.detach(), reconstruction_target=target_reconstruction.detach(),
        alignment=alignment.detach(), specificity=specificity.detach(),
        discriminator_behavior=loss_br_discriminator.detach(), discriminator_domain=loss_ds_discriminator.detach())
