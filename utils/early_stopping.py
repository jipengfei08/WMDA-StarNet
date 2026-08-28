"""
Early Stopping 早停策略
"""

import copy


class EarlyStopper:
    """
    早停策略，当验证集损失连续patience个epoch没有改善时停止训练

    Args:
        patience: 容忍epoch数
        delta: 改善阈值
        verbose: 是否打印日志
        restore_best_weights: 是否恢复最佳权重
    """
    def __init__(self, patience=30, delta=1e-4, verbose=False, restore_best_weights=True):
        self.patience = patience
        self.delta = delta
        self.verbose = verbose
        self.restore_best_weights = restore_best_weights
        self.counter = 0
        self.best_loss = float('inf')
        self.early_stop = False
        self.best_model = None

    def __call__(self, val_loss, model):
        if val_loss <= self.best_loss - self.delta:
            self.counter = 0
            self.best_loss = val_loss
            self.best_model = copy.deepcopy(model.state_dict())
        else:
            self.counter += 1
            if self.verbose:
                print(f"EarlyStopping counter: {self.counter} out of {self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
                if self.verbose:
                    print("Early stopping triggered.")

    def load_best_model(self, model):
        if self.restore_best_weights and self.best_model is not None:
            model.load_state_dict(self.best_model)
            if self.verbose:
                print("Best model weights restored.")
