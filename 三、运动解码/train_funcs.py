import torch
import torch.nn as nn
import numpy as np
import random
from sklearn.metrics import r2_score

def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    for batch_spike, batch_kin in dataloader:
        batch_spike, batch_kin = batch_spike.to(device), batch_kin.to(device)

        optimizer.zero_grad()

        results = model(batch_spike)
        if isinstance(results, tuple):
            outputs, aux_loss = results
            loss = criterion(outputs, batch_kin) + aux_loss
        else:
            outputs = results
            loss = criterion(outputs, batch_kin)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * batch_spike.size(0)
    return total_loss / len(dataloader.dataset)

def validate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for batch_spike, batch_kin in dataloader:
            batch_spike, batch_kin = batch_spike.to(device), batch_kin.to(device)

            results = model(batch_spike)
            if isinstance(results, tuple):
                outputs, aux_loss = results
                loss = criterion(outputs, batch_kin) + aux_loss
            else:
                outputs = results
                loss = criterion(outputs, batch_kin)

            total_loss += loss.item() * batch_spike.size(0)

            all_preds.append(outputs.cpu().numpy())
            all_targets.append(batch_kin.cpu().numpy())

    avg_loss = total_loss / len(dataloader.dataset)

    all_preds = np.concatenate(all_preds, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)

    avg_r2 = r2_score(all_targets, all_preds)

    return avg_loss, avg_r2

def train_model(model, train_loader, val_loader, device, cfg, ckpt_path):
    """
    主训练流程：包含早停逻辑和最佳模型保存
    """
    model.to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay
    )

    best_val_r2 = float('-inf')
    epochs_no_improve = 0  # 早停计数器

    for epoch in range(cfg.n_epochs):
        # 1. 训练步
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)

        # 2. 验证步
        val_loss, val_r2 = validate(model, val_loader, criterion, device)

        # 3. 打印日志
        print(f"Epoch {epoch+1}/{cfg.n_epochs} | "
              f"Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f} | "
              f"Val R2: {val_r2:.4f}")

        # 4. 早停与模型保存判断
        if val_r2 > best_val_r2:
            best_val_r2 = val_r2
            epochs_no_improve = 0  # 重置计数器

            # 保存表现最好的模型权重
            torch.save(model.state_dict(), ckpt_path)
        else:
            epochs_no_improve += 1

            # 检查是否触发早停
            if epochs_no_improve >= cfg.patience:
                print(f"连续 {cfg.patience} 个 Epoch 表现未提升，触发早停。")
                break

    print(f"训练结束，最佳验证集 R2: {best_val_r2:.4f}，模型已保存至: {ckpt_path}")

def eval_model(model, dataloader, device):
    """
    对最终模型进行深度评估，返回详细指标
    """
    model.eval()
    all_preds, all_targets = [], []

    with torch.no_grad():
        for batch_spike, batch_kin in dataloader:
            batch_spike = batch_spike.to(device)

            results = model(batch_spike)
            if isinstance(results, tuple):
                outputs, _ = results
            else:
                outputs = results

            all_preds.append(outputs.cpu().numpy())
            all_targets.append(batch_kin.numpy())

    preds = np.concatenate(all_preds)
    targets = np.concatenate(all_targets)

    # 详细指标计算
    r2 = r2_score(targets, preds)

    return targets, preds, r2

def set_seed(seed):
    """
    Set the random seed for reproducibility.

    Parameters:
    - seed (int): The seed value.
    """
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
