import torch
import torch.nn as nn
import torch.optim as optim
import swanlab
import os
from config import Config
from data_loader import get_dataloaders
from models import get_teacher_model
from utils import save_checkpoint
import time

def train_teacher():
    # 1. 临时覆盖配置，专门用于Teacher训练
    Config.exp_name = "Teacher_ResNet34_Pretrain"
    
    print("Initializing SwanLab for Teacher...")
    swanlab.init(
        project=Config.project_name,
        experiment_name=Config.exp_name,
        config={k: v for k, v in Config.__dict__.items() if not k.startswith('__')}
    )

    trainloader, testloader = get_dataloaders()
    model = get_teacher_model(num_classes=Config.num_classes).to(Config.device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=Config.learning_rate, momentum=Config.momentum, weight_decay=Config.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=Config.epochs)

    best_acc = 0.0

    print(">>> Start Training Teacher (ResNet34)...")
    for epoch in range(Config.epochs):
        model.train()
        running_loss = 0.0
        for inputs, targets in trainloader:
            inputs, targets = inputs.to(Config.device), targets.to(Config.device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        # 评估
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, targets in testloader:
                inputs, targets = inputs.to(Config.device), targets.to(Config.device)
                outputs = model(inputs)
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()
        
        acc = 100. * correct / total
        scheduler.step()
        
        print(f"Epoch {epoch+1} | Loss: {running_loss/len(trainloader):.4f} | Acc: {acc:.2f}%")
        
        swanlab.log({"Teacher/Loss": running_loss/len(trainloader), "Teacher/Acc": acc})

        # 保存最好的 Teacher 权重
        if acc > best_acc:
            best_acc = acc
            if not os.path.exists(Config.checkpoint_dir):
                os.makedirs(Config.checkpoint_dir)
            # 保存为 teacher_best.pth
            torch.save(model.state_dict(), os.path.join(Config.checkpoint_dir, 'teacher_best.pth'))
            print("Serveral Best Teacher Saved!")

if __name__ == '__main__':
    train_teacher()