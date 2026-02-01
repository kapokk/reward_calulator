import torch
class Reward:
    def reward_a(self, X):
        r = torch.exp(X) #calculate
        return r
    
    def reward_b(self, X):
        r = torch.log(torch.abs(X) + 1e-8) #calculate
        return r