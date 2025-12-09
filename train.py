
import os
import torch
import torch.optim as optim
import swanlab  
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
    config_dict = {k: v for k, v in Config.__dict__.items() if not k.startswith('__') and not callable(v)}
    
    swanlab.init(
        project=Config.project_name,
        experiment_name=Config.exp_name,
        config=config_dict
    )
    
    print(f"Project Configuration:\n Dataset: {Config.dataset}\n Teacher: ResNet34\n Student: ResNet18\n Alpha: {Config.alpha}, Temp: {Config.temperature}")
    
    trainloader, testloader = get_dataloaders()
    teacher = get_teacher_model(num_classes=Config.num_classes).to(Config.device)
    student = get_student_model(num_classes=Config.num_classes).to(Config.device)
    
    teacher_path = './checkpoints/teacher_best.pth'
    
    if os.path.exists(teacher_path):
        state_dict = torch.load(teacher_path, map_location=Config.device)
        teacher.load_state_dict(state_dict)
        print(">>> Teacher loaded successfully!")
    else:
        print("!!! WARNING: No pretrained teacher found. Distilling from random noise! (Only for debug)")
    
    for param in teacher.parameters():
        param.requires_grad = False
    
    optimizer = optim.SGD(student.parameters(), lr=Config.learning_rate, momentum=Config.momentum, weight_decay=Config.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=Config.epochs)
    criterion = KDLoss(Config.temperature, Config.alpha)
    
    best_acc = 0.0
    
    # 4. 训练循环
    for epoch in range(Config.epochs):
        start_time = time.time()
        
        loss, train_acc = train_one_epoch(student, teacher, trainloader, optimizer, criterion)
        test_acc = evaluate(student, testloader)
        
        current_lr = optimizer.param_groups[0]['lr']
        scheduler.step()
        
        duration = time.time() - start_time
        
        is_best = test_acc > best_acc
        best_acc = max(test_acc, best_acc)
        
        swanlab.log({
            "Train/Loss": loss,
            "Train/Accuracy": train_acc,
            "Test/Accuracy": test_acc,
            "Best/Accuracy": best_acc,
            "Train/Learning_Rate": current_lr,
        }, step=epoch+1)

        save_checkpoint({
            'epoch': epoch + 1,
            'state_dict': student.state_dict(),
            'best_acc': best_acc,
            'optimizer': optimizer.state_dict(),
        }, is_best)
        
    print("Training Finished!")

if __name__ == '__main__':
    main()