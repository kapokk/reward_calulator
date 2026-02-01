import Rewards
import enum
import inspect
import torch
import torch.nn.functional as F
import torch.nn as nn

#TODO 每个rew只有一个scale_k参数
class ConstraintFunction:
    """约束函数类，避免闭包问题"""
    def __init__(self, rew_func, constraint_func, scale_k, constraint_type):
        self.rew_func = rew_func
        self.constraint_func = constraint_func
        self.scale_k = scale_k
        self.constraint_type = constraint_type
        
    
    def __call__(self, X):
        if self.constraint_type == Constraint.Type.EQUAL:
            return self.reward_scaled_func(X, self.rew_func, self.constraint_func, self.scale_k)
        elif self.constraint_type == Constraint.Type.LESS_THAN:
            constraint_loss = self.reward_scaled_func(X, self.rew_func,self.constraint_func, self.scale_k)
            return torch.max(constraint_loss, torch.tensor(0.0))
        elif self.constraint_type == Constraint.Type.GREATER_THAN:
            constraint_loss = self.reward_scaled_func(X, self.rew_func, self.constraint_func, self.scale_k)
            return torch.max(-constraint_loss, torch.tensor(0.0))
    def reward_scaled_func(self, X,rew_func,constraint_func,scale):
        
        return  scale *rew_func(X) - constraint_func(X)
class Constraint:
    
    class Type(enum.Enum):
        EQUAL = 0
        LESS_THAN = 1
        GREATER_THAN = 2
    
    def __init__(self, rewards_obj):
        self.constraints = []
        self.rewards = {}
        self.parameters = nn.ParameterList()
        self.scale_k_dict = {}  # 存储每个 reward 函数对应的 scale_k
        # 读取 Reward 类的所有方法
        for name, method in inspect.getmembers(rewards_obj, predicate=inspect.ismethod):
            if not name.startswith('_'):  # 忽略私有方法和特殊方法
                self.rewards[name] = method
                # 为每个 reward 函数创建一个 scale_k 参数
                scale_k = nn.Parameter(torch.tensor(1.0), requires_grad=True)
                self.scale_k_dict[name] = scale_k
                self.parameters.append(scale_k)
        
    def add_constraint(self, rew_name: str, constraint_func, constraint_type: Type):
        """
        根据奖励函数名和约束类型创建约束
        
        Args:
            rew_name: 奖励函数名称（如 'reward_a'）
            constraint_func: 约束函数
            constraint_type: 约束类型（EQUAL, LESS_THAN, GREATER_THAN）
        """
        if rew_name not in self.rewards:
            raise ValueError(f"奖励函数 {rew_name} 不存在")
        
        rew_func = self.rewards[rew_name]
        # 获取该 reward 函数对应的 scale_k（不创建新的）
        scale_k = self.scale_k_dict[rew_name]
        constraint_fn = ConstraintFunction(rew_func, constraint_func, scale_k, constraint_type)
        
        self.constraints.append({
            'rew_name': rew_name,
            'func': constraint_func,
            'type': constraint_type,
            'scale': scale_k,
            'constraint': constraint_fn
        })
    

    
    def make_loss(self):
        """
        创建损失函数
        返回一个可调用的 loss(X) 函数，计算所有约束的均值
        """
        def loss(X):
            constraint_values = []
            for constraint_dict in self.constraints:
                constraint_fn = constraint_dict['constraint']
                value = constraint_fn(X)
                constraint_values.append(value)
            #print("constraint_values:", constraint_values)
            # 求均值
            if constraint_values:
                return torch.mean(torch.sum(torch.stack(constraint_values),dim=0))
            else:
                return torch.tensor(0.0)
        
        return loss