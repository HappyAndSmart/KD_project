import torch
import torch.nn as nn
import torchvision.models as models

def get_student_model(num_classes=100):
    """
    定义学生网络 (ResNet-18)
    针对 CIFAR-10/100 数据集进行了结构适配
    """
    # 1. 加载 torchvision 的标准 ResNet18 结构
    model = models.resnet18(weights=None)

    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)

    # 3. 移除第一层 MaxPool
    model.maxpool = nn.Identity() # type: ignore


    model.fc = nn.Linear(512, num_classes)

    return model

if __name__ == '__main__':
    # 简单的测试代码
    net = get_student_model(100)
    x = torch.randn(2, 3, 32, 32)
    y = net(x)
    print(f"Student Output shape: {y.shape}") # 应该是 [2, 100]