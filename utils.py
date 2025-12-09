import torch
import torch.nn as nn
import torch.nn.functional as F
import os

class KDLoss(nn.Module):
    '''
    Knowledge Distillation Loss
    '''
    def __init__(self, temperature, alpha):
        super(KDLoss, self).__init__()
        self.T = temperature
        self.alpha = alpha
        self.hard_criterion = nn.CrossEntropyLoss()
        self.soft_criterion = nn.KLDivLoss(reduction='batchmean')

    def forward(self, student_logits, teacher_logits, targets):
        # 1. Hard Loss: 学生 vs 真实标签
        hard_loss = self.hard_criterion(student_logits, targets)

        # 2. Soft Loss: 学生 vs 教师 (都经过 Temperature Softmax)
        soft_targets = F.softmax(teacher_logits / self.T, dim=1)
        soft_prob = F.log_softmax(student_logits / self.T, dim=1)
        
        # 注意: PyTorch的KLDivLoss需要输入 log_softmax
        # 还要乘以 T^2 保持梯度量级
        soft_loss = self.soft_criterion(soft_prob, soft_targets) * (self.T * self.T)

        # 3. 总 Loss
        total_loss = (1 - self.alpha) * hard_loss + self.alpha * soft_loss
        return total_loss, hard_loss.item(), soft_loss.item()

def save_checkpoint(state, is_best, filename='checkpoint.pth'):
    if not os.path.exists('./checkpoints'):
        os.makedirs('./checkpoints')
    torch.save(state, os.path.join('./checkpoints', filename))
    if is_best:
        torch.save(state, os.path.join('./checkpoints', 'model_best.pth'))