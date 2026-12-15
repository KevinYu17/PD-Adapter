from abc import ABCMeta, abstractmethod


class BaseLR:
    __metaclass__ = ABCMeta

    @abstractmethod
    def get_lr(self, cur_iter):
        pass


class PolyLR(BaseLR):
    def __init__(self, start_lr, lr_power, total_iters):
        self.start_lr = start_lr
        self.lr_power = lr_power
        self.total_iters = total_iters + 0.0

    def get_lr(self, cur_iter):
        return self.start_lr * ((1 - float(cur_iter) / self.total_iters) ** self.lr_power)


class WarmUpPolyLR(BaseLR):
    def __init__(self, start_lr, lr_power, total_iters, warmup_steps):
        self.start_lr = start_lr
        self.lr_power = lr_power
        self.total_iters = total_iters + 0.0
        self.warmup_steps = warmup_steps

    def get_lr(self, cur_iter):
        if cur_iter < self.warmup_steps:
            return self.start_lr * (cur_iter / self.warmup_steps)
        else:
            return self.start_lr * ((1 - float(cur_iter) / self.total_iters) ** self.lr_power)


class MultiStageLR(BaseLR):
    def __init__(self, lr_stages):
        assert type(lr_stages) in [list, tuple] and len(lr_stages[0]) == 2, (
            "lr_stages must be list or tuple, with [iters, lr] format"
        )
        self._lr_stagess = lr_stages

    def get_lr(self, epoch):
        for it_lr in self._lr_stagess:
            if epoch < it_lr[0]:
                return it_lr[1]


class LinearIncreaseLR(BaseLR):
    def __init__(self, start_lr, end_lr, warm_iters):
        self._start_lr = start_lr
        self._end_lr = end_lr
        self._warm_iters = warm_iters
        self._delta_lr = (end_lr - start_lr) / warm_iters

    def get_lr(self, cur_epoch):
        return self._start_lr + cur_epoch * self._delta_lr


# 在 utils/lr_policy.py 中添加
import math

class WarmUpCosineAnnealingLR(BaseLR):
    def __init__(self, start_lr, min_lr, total_iters, warmup_steps, cycles=1):
        self.start_lr = start_lr
        self.min_lr = min_lr
        self.total_iters = total_iters
        self.warmup_steps = warmup_steps
        self.cycles = cycles  # restart次数, 奇数，保证最后一个周期是下降的，(cycle+1)/2是2pi的周期数
        
    def get_lr(self, cur_iter):
        if cur_iter < self.warmup_steps:
            return self.start_lr * (cur_iter / self.warmup_steps)
        else:
            if cur_iter < 6 * self.warmup_steps:
                self.progress = (cur_iter - self.warmup_steps) / (self.total_iters - self.warmup_steps)
                return self.min_lr + (self.start_lr - self.min_lr) * 0.5 * (1 + math.cos(math.pi * self.progress * self.cycles))
            else:
                # if cur_iter < 20 * self.warmup_steps:
                #     return self.min_lr + (self.start_lr - self.min_lr) * 0.5 * (1 + math.cos(math.pi * self.progress * self.cycles))
                # else:
                #     return (self.min_lr + (self.start_lr - self.min_lr) * 0.5 * (1 + math.cos(math.pi * self.progress * self.cycles)))*0.5
                # self.progress = (cur_iter - self.warmup_steps) / (self.total_iters - self.warmup_steps)
                return self.min_lr + (self.start_lr - self.min_lr) * 0.5 * (1 + math.cos(math.pi * self.progress * self.cycles))
  

class WarmUpDualPolyLR(BaseLR):
    def __init__(self, start_lr, min_lr, total_iters, warmup_steps, cycles=1, lr_power=0.8):
        self.start_lr = start_lr
        self.min_lr = min_lr
        self.total_iters = total_iters
        self.warmup_steps = warmup_steps
        self.cycles = cycles  # restart次数, 奇数，保证最后一个周期是下降的，(cycle+1)/2是2pi的周期数
        self.now_lr = start_lr
        self.lr_power = lr_power
        
    def get_lr(self, cur_iter):
        if cur_iter < self.warmup_steps:
            return self.start_lr * (cur_iter / self.warmup_steps)
        else:
            if cur_iter < 5 * self.warmup_steps:
                self.progress = (cur_iter - self.warmup_steps) / (self.total_iters - self.warmup_steps)
                self.now_lr = self.min_lr + (self.start_lr - self.min_lr) * 0.5 * (1 + math.cos(math.pi * self.progress * self.cycles))
                return self.now_lr
            else:
                lr = self.now_lr * (1 - ((cur_iter - 5 * self.warmup_steps) / (self.total_iters - 5 * self.warmup_steps)) ** self.lr_power)
                if lr > 5e-6:
                    return lr
                return 5e-6


class WarmUpCosineAnnealingLR_decay(BaseLR):
    """
    Warmup + Cosine Annealing with Peak Decay (可复用版本)
    
    Args:
        start_lr: 初始最大学习率
        min_lr: 最小学习率（余弦底线）
        total_iters: 总迭代步数
        warmup_steps: warmup步数
        cycles: 余弦周期数（含重启）
        lr_power: 
    """

    def __init__(self, start_lr, min_lr, total_iters, warmup_steps,
                 cycles=1, lr_power=2):
        self.start_lr = start_lr
        self.init_start_lr = start_lr  # 用于计算逐周期衰减
        self.min_lr = min_lr
        self.total_iters = total_iters
        self.warmup_steps = warmup_steps

        self.cycles = cycles
        self.lr_power = lr_power

    def get_lr(self, cur_iter):
        # ---------- warmup ----------
        if cur_iter < self.warmup_steps:
            return self.start_lr * (cur_iter / self.warmup_steps)
        else:
            self.progress = (cur_iter - self.warmup_steps) / (self.total_iters - self.warmup_steps)
            return self.min_lr + (self.start_lr - self.min_lr) * 0.5 * (1 + math.cos(math.pi * self.progress * self.cycles)) * (1-self.progress)**self.lr_power
