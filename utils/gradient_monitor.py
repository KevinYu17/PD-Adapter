"""
梯度监控工具
用于在训练过程中监控模型各个模块的梯度信息，帮助发现梯度爆炸或消失问题
"""

import torch
import torch.nn as nn
from collections import defaultdict
import numpy as np


class GradientMonitor:
    """
    梯度监控器，用于监控模型各个模块的梯度统计信息
    
    使用方法:
    1. 创建监控器: monitor = GradientMonitor(model, tb_writer)
    2. 注册要监控的模块: monitor.register_module("spm", model.backbone.spm)
    3. 在训练循环中调用: monitor.log_gradients(iteration)
    4. 训练结束后移除钩子: monitor.remove_hooks()
    
    示例:
        monitor = GradientMonitor(model, tb_writer)
        monitor.register_module("backbone.spm", model.backbone.spm)
        monitor.register_module("backbone.interactions", model.backbone.interactions)
        
        # 训练循环
        loss.backward()
        monitor.log_gradients(iteration)
        optimizer.step()
    """
    
    def __init__(self, tb_writer=None, log_interval=1):
        """
        初始化梯度监控器
        
        Args:
            tb_writer: TensorBoard SummaryWriter对象，用于记录梯度信息
            log_interval: 日志记录间隔，每隔多少次迭代记录一次
        """
        self.tb_writer = tb_writer
        self.log_interval = log_interval
        self.hooks = []
        self.grad_stats = defaultdict(dict)
        self.module_names = {}
        
    def register_module(self, name, module):
        """
        注册要监控的模块
        
        Args:
            name: 模块名称，用于在TensorBoard中显示
            module: 要监控的nn.Module
        """
        # 为模块中所有有梯度的参数注册钩子
        for param_name, param in module.named_parameters():
            if param.requires_grad:
                full_name = f"{name}/{param_name}"
                hook = param.register_hook(
                    lambda grad, n=full_name: self._gradient_hook(grad, n)
                )
                self.hooks.append(hook)
                self.module_names[full_name] = True
                
    def register_parameter(self, name, parameter):
        """
        注册单个参数进行监控
        
        Args:
            name: 参数名称
            parameter: torch.nn.Parameter或tensor
        """
        if parameter.requires_grad:
            hook = parameter.register_hook(
                lambda grad, n=name: self._gradient_hook(grad, n)
            )
            self.hooks.append(hook)
            self.module_names[name] = True
    
    def _gradient_hook(self, grad, name):
        """
        梯度钩子函数，在反向传播时自动调用
        
        Args:
            grad: 梯度tensor
            name: 参数名称
        """
        if grad is None:
            self.grad_stats[name] = {
                'mean': 0.0,
                'std': 0.0,
                'max': 0.0,
                'min': 0.0,
                'norm': 0.0,
                'is_nan': False,
                'is_inf': False,
                'none': True
            }
            return
        
        # 计算梯度统计信息
        grad_data = grad.detach()
        self.grad_stats[name] = {
            'mean': grad_data.mean().item(),
            'std': grad_data.std().item(),
            'max': grad_data.max().item(),
            'min': grad_data.min().item(),
            'norm': grad_data.norm().item(),
            'abs_mean': grad_data.abs().mean().item(),
            'is_nan': torch.isnan(grad_data).any().item(),
            'is_inf': torch.isinf(grad_data).any().item(),
            'none': False
        }
    
    def log_gradients(self, iteration):
        """
        将梯度统计信息记录到TensorBoard
        
        Args:
            iteration: 当前迭代次数
        """
        if iteration % self.log_interval != 0:
            return
            
        if self.tb_writer is None:
            return
        
        for name, stats in self.grad_stats.items():
            if stats.get('none', False):
                # 参数没有梯度
                self.tb_writer.add_scalar(f"gradients/{name}/none", 1.0, iteration)
                continue
                
            # 记录各项统计信息
            self.tb_writer.add_scalar(f"gradients/{name}/mean", stats['mean'], iteration)
            self.tb_writer.add_scalar(f"gradients/{name}/std", stats['std'], iteration)
            self.tb_writer.add_scalar(f"gradients/{name}/max", stats['max'], iteration)
            self.tb_writer.add_scalar(f"gradients/{name}/min", stats['min'], iteration)
            self.tb_writer.add_scalar(f"gradients/{name}/norm", stats['norm'], iteration)
            self.tb_writer.add_scalar(f"gradients/{name}/abs_mean", stats['abs_mean'], iteration)
            
            # 记录异常情况
            if stats['is_nan']:
                self.tb_writer.add_scalar(f"gradients/{name}/has_nan", 1.0, iteration)
            if stats['is_inf']:
                self.tb_writer.add_scalar(f"gradients/{name}/has_inf", 1.0, iteration)
        
        # 清空统计信息，准备下一次记录
        self.grad_stats.clear()
    
    def print_gradient_stats(self, iteration=None):
        """
        打印梯度统计信息到控制台
        
        Args:
            iteration: 当前迭代次数（可选）
        """
        if not self.grad_stats:
            print("没有梯度统计信息")
            return
        
        header = f"\n{'='*80}\n"
        if iteration is not None:
            header += f"梯度统计信息 - 迭代 {iteration}\n"
        else:
            header += "梯度统计信息\n"
        header += f"{'='*80}"
        print(header)
        
        print(f"{'模块名称':<40} {'范数':<12} {'均值':<12} {'标准差':<12} {'异常':<8}")
        print("-" * 80)
        
        for name, stats in sorted(self.grad_stats.items()):
            if stats.get('none', False):
                print(f"{name:<40} {'None':<12} {'None':<12} {'None':<12} {'无梯度':<8}")
                continue
            
            # 检查异常
            warnings = []
            if stats['is_nan']:
                warnings.append("NaN")
            if stats['is_inf']:
                warnings.append("Inf")
            if stats['norm'] > 100:
                warnings.append("大梯度")
            if stats['norm'] < 1e-6:
                warnings.append("小梯度")
            
            warning_str = ",".join(warnings) if warnings else "正常"
            
            print(f"{name:<40} {stats['norm']:<12.6f} {stats['mean']:<12.6f} {stats['std']:<12.6f} {warning_str:<8}")
        
        print("=" * 80 + "\n")
    
    def check_gradient_health(self):
        """
        检查梯度健康状况，返回问题列表
        
        Returns:
            dict: 包含各种梯度问题的字典
        """
        issues = {
            'nan_gradients': [],
            'inf_gradients': [],
            'exploding_gradients': [],  # norm > 100
            'vanishing_gradients': [],  # norm < 1e-7
            'no_gradients': []
        }
        
        for name, stats in self.grad_stats.items():
            if stats.get('none', False):
                issues['no_gradients'].append(name)
                continue
                
            if stats['is_nan']:
                issues['nan_gradients'].append(name)
            if stats['is_inf']:
                issues['inf_gradients'].append(name)
            if stats['norm'] > 100:
                issues['exploding_gradients'].append((name, stats['norm']))
            if stats['norm'] < 1e-7:
                issues['vanishing_gradients'].append((name, stats['norm']))
        
        return issues
    
    def remove_hooks(self):
        """移除所有注册的钩子"""
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()
        self.grad_stats.clear()
        self.module_names.clear()
        
    def __del__(self):
        """析构函数，确保钩子被移除"""
        self.remove_hooks()


class GradientMonitorSimple:
    """
    简化版梯度监控器，只监控指定模块的整体梯度范数
    
    使用方法更简单，适合快速检查
    """
    
    def __init__(self, tb_writer=None):
        self.tb_writer = tb_writer
        self.hooks = []
        self.grad_norms = {}
        
    def watch(self, name, module):
        """
        监控指定模块
        
        Args:
            name: 模块名称
            module: nn.Module
        """
        for param_name, param in module.named_parameters():
            if param.requires_grad:
                full_name = f"{name}/{param_name}"
                hook = param.register_hook(
                    lambda grad, n=full_name: self._save_grad_norm(grad, n)
                )
                self.hooks.append(hook)
    
    def _save_grad_norm(self, grad, name):
        """保存梯度范数"""
        if grad is not None:
            self.grad_norms[name] = grad.norm().item()
        else:
            self.grad_norms[name] = 0.0
    
    def log(self, iteration):
        """记录到TensorBoard"""
        if self.tb_writer:
            for name, norm in self.grad_norms.items():
                self.tb_writer.add_scalar(f"grad_norm/{name}", norm, iteration)
        self.grad_norms.clear()
    
    def remove_hooks(self):
        """移除钩子"""
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()


def create_gradient_monitor_for_adapter(model, tb_writer=None, detailed=True):
    """
    为DINOv3 Adapter模型创建梯度监控器的便捷函数
    
    Args:
        model: 模型对象
        tb_writer: TensorBoard writer
        detailed: 是否使用详细监控（True）或简单监控（False）
    
    Returns:
        GradientMonitor对象
    """
    if detailed:
        monitor = GradientMonitor(tb_writer=tb_writer, log_interval=10)
    else:
        monitor = GradientMonitorSimple(tb_writer=tb_writer)
    
    # 尝试访问backbone（适配不同的模型包装）
    try:
        # 处理DDP包装的情况
        if hasattr(model, 'module'):
            backbone = model.module.backbone
        else:
            backbone = model.backbone
        
        # 注册关键模块
        if hasattr(backbone, 'spm'):
            monitor.register_module("adapter/spm", backbone.spm) if detailed else monitor.watch("adapter/spm", backbone.spm)
            print("✓ 已注册监控: adapter/spm")
        
        if hasattr(backbone, 'interactions'):
            monitor.register_module("adapter/interactions", backbone.interactions) if detailed else monitor.watch("adapter/interactions", backbone.interactions)
            print("✓ 已注册监控: adapter/interactions")
        
        if hasattr(backbone, 'pseudo_depth_extractor'):
            monitor.register_module("adapter/pseudo_depth_extractor", backbone.pseudo_depth_extractor) if detailed else monitor.watch("adapter/pseudo_depth_extractor", backbone.pseudo_depth_extractor)
            print("✓ 已注册监控: adapter/pseudo_depth_extractor")
            
        if hasattr(backbone, 'level_embed'):
            monitor.register_parameter("adapter/level_embed", backbone.level_embed) if detailed else None
            print("✓ 已注册监控: adapter/level_embed")
        
        # 注册解码器
        if hasattr(model, 'module'):
            decode_head = model.module.decode_head
        else:
            decode_head = model.decode_head
            
        monitor.register_module("decoder/decode_head", decode_head) if detailed else monitor.watch("decoder/decode_head", decode_head)
        print("✓ 已注册监控: decoder/decode_head")
        
    except AttributeError as e:
        print(f"警告: 无法访问某些模块 - {e}")
    
    return monitor

