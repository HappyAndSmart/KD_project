# train.py
import torch
import torch.optim as optim
import swanlab  # <--- 1. 导入 swanlab
from config import Config
from data_loader import get_dataloaders
from models import get_teacher_model, get_student_model
from utils import KDLoss, save_checkpoint
import time

def train_one_epoch(student, teacher, loader, optimizer, criterion):
    student.train()
    teacher.eval()
    
    running_loss = 0.0
    correct = 0
    total = 0
    
    # 记录每个 step 的 loss 也可以，但为了图表清晰，我们记录 epoch 平均值
    for inputs, targets in loader:
        inputs, targets = inputs.to(Config.device), targets.to(Config.device)
        
        with torch.no_grad():
            teacher_logits = teacher(inputs)
        
        student_logits = student(inputs)
        
        loss, l_hard, l_soft = criterion(student_logits, teacher_logits, targets)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = student_logits.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()
        
    return running_loss / len(loader), 100. * correct / total

def evaluate(model, loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(Config.device), targets.to(Config.device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    return 100. * correct / total

def main():
    # --- 2. 初始化 SwanLab ---
    print("Initializing SwanLab...")
    # 将 Config 类转为字典，以便记录超参数
    config_dict = {k: v for k, v in Config.__dict__.items() if not k.startswith('__') and not callable(v)}
    
    swanlab.init(
        project=Config.project_name,
        experiment_name=Config.exp_name,
        config=config_dict
    )
    
    print(f"Project Configuration:\n Dataset: {Config.dataset}\n Teacher: ResNet34\n Student: ResNet18\n Alpha: {Config.alpha}, Temp: {Config.temperature}")
    
    # 1. 准备数据
    trainloader, testloader = get_dataloaders()
    
    # 2. 准备模型
    print("Initializing models...")
    teacher = get_teacher_model(num_classes=Config.num_classes).to(Config.device)
    student = get_student_model(num_classes=Config.num_classes).to(Config.device)
    
    # 注意：实际作业中，Teacher 应该加载预训练权重
    # teacher.load_state_dict(torch.load('teacher_checkpoint.pth'))
    
    # 3. 定义优化器和Loss
    optimizer = optim.SGD(student.parameters(), lr=Config.learning_rate, momentum=Config.momentum, weight_decay=Config.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=Config.epochs)
    criterion = KDLoss(Config.temperature, Config.alpha)
    
    best_acc = 0.0
    
    # 4. 训练循环
    for epoch in range(Config.epochs):
        start_time = time.time()
        
        # 训练和测试
        loss, train_acc = train_one_epoch(student, teacher, trainloader, optimizer, criterion)
        test_acc = evaluate(student, testloader)
        
        # 获取当前学习率
        current_lr = optimizer.param_groups[0]['lr']
        scheduler.step()
        
        duration = time.time() - start_time
        
        is_best = test_acc > best_acc
        best_acc = max(test_acc, best_acc)
        
        # --- 3. SwanLab 记录关键指标 ---
        swanlab.log({
            "Train/Loss": loss,
            "Train/Accuracy": train_acc,
            "Test/Accuracy": test_acc,
            "Best/Accuracy": best_acc,
            "Train/Learning_Rate": current_lr,
        }, step=epoch+1)
        
        print(f"Epoch {epoch+1}/{Config.epochs} | Time: {duration:.1f}s | Loss: {loss:.4f} | Train Acc: {train_acc:.2f}% | Test Acc: {test_acc:.2f}% | Best: {best_acc:.2f}%")
        
        save_checkpoint({
            'epoch': epoch + 1,
            'state_dict': student.state_dict(),
            'best_acc': best_acc,
            'optimizer': optimizer.state_dict(),
        }, is_best)
        
    print("Training Finished!")

if __name__ == '__main__':
    main()