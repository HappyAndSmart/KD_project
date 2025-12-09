# config.py
import torch

class Config:
    project_name = "KD_ResNet_CIFAR100"  
    exp_name = "Student_ResNet18_KD"    
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_workers = 4

    data_path = './data'
    checkpoint_dir = './checkpoints'

    dataset = 'CIFAR100'
    num_classes = 100
    
    # 训练超参数
    epochs = 50           
    batch_size = 128
    learning_rate = 0.1
    momentum = 0.9
    weight_decay = 5e-4
    
    # 知识蒸馏参数
    temperature = 4.0     
    alpha = 0.5           
    
    save_best = True