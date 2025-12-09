import torch
import torch.nn as nn
import torchvision.models as models

def get_teacher_model(num_classes=100, pretrained=False):

    model = models.resnet34(weights=None)


    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)


    model.maxpool = nn.Identity() # type: ignore


    model.fc = nn.Linear(512, num_classes)

    return model

if __name__ == '__main__':
    # 简单的测试代码，用于验证网络输出形状是否正确
    net = get_teacher_model(100)
    x = torch.randn(2, 3, 32, 32)
    y = net(x)
    print(f"Teacher Output shape: {y.shape}") # 应该是 [2, 100]