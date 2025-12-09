import torch
import torchvision
import torchvision.transforms as transforms
from config import Config

def get_dataloaders():
    # 图像增强：研究生作业需要体现数据处理的严谨性
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
    ])

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
    ])

    if Config.dataset == 'CIFAR100':
        trainset = torchvision.datasets.CIFAR100(root=Config.data_path, train=True, 
                                                download=True, transform=train_transform)
        testset = torchvision.datasets.CIFAR100(root=Config.data_path, train=False, 
                                               download=True, transform=test_transform)
    else:
        # Fallback to CIFAR10
        trainset = torchvision.datasets.CIFAR10(root=Config.data_path, train=True, 
                                               download=True, transform=train_transform)
        testset = torchvision.datasets.CIFAR10(root=Config.data_path, train=False, 
                                              download=True, transform=test_transform)

    trainloader = torch.utils.data.DataLoader(trainset, batch_size=Config.batch_size, 
                                             shuffle=True, num_workers=Config.num_workers)
    testloader = torch.utils.data.DataLoader(testset, batch_size=Config.batch_size, 
                                            shuffle=False, num_workers=Config.num_workers)
    
    return trainloader, testloader