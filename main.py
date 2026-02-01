import torch
import torch.optim as optim
from Rewards import Reward
from Constraint import Constraint

def main():
    # 创建 Reward 实例
    reward = Reward()
    
    # 创建 Constraint 实例
    constraint = Constraint(reward)
    
    # 添加一些约束
    #constraint.add_constraint('reward_a', lambda X: X * 0.5, Constraint.Type.LESS_THAN)
    constraint.add_constraint('reward_b', reward.reward_a, Constraint.Type.LESS_THAN)
    
    # 从高斯分布采样一组 X (均值=0, 标准差=1, 采样1000个)
    X = torch.randn(1000, requires_grad=False)
    
    # 创建损失函数
    loss_fn = constraint.make_loss()
    
    
    
    
    # 创建优化器
    optimizer = optim.SGD(constraint.parameters, lr=1e-2)
    
    # 优化循环
    #num_epochs = 10000
    loss = 1
    epoch = 0
    while loss > 1e-4:
        optimizer.zero_grad()
        
        # 计算损失
        loss = loss_fn(X)
        
        # 反向传播
        loss.backward()
        
        # 优化步骤
        optimizer.step()
        
        # 打印进度
        if (epoch + 1) % 10 == 0:
            scale_str = ", ".join([f"scale_{i}: {param.item():.6f}" for i, param in enumerate(constraint.parameters)])
            print(f"Epoch {epoch + 1}, Loss: {loss.item():.6f}, {scale_str}")
        epoch += 1
        
    print(f"\n优化完成！")
    for i, param in enumerate(constraint.parameters):
        print(f"约束 {i + 1} 的缩放参数 k: {param.item():.6f}")
    print(f"最终 Loss: {loss_fn(X).item():.6f}")

if __name__ == "__main__":
    main()
