import matplotlib.pyplot as plt
import numpy as np
import torch

def plot_loss_acc(train_losses, train_accs, test_losses, test_accs, epochs):
    """绘制训练/测试损失曲线和准确率曲线"""
    plt.figure(figsize=(12, 4))
    # 损失曲线
    plt.subplot(1, 2, 1)
    plt.plot(range(1, epochs + 1), train_losses, label='Train Loss', color='blue')
    plt.plot(range(1, epochs + 1), test_losses, label='Test Loss', color='red')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training & Test Loss Curve')
    plt.legend()
    plt.grid(True, alpha=0.3)
    # 准确率曲线
    plt.subplot(1, 2, 2)
    plt.plot(range(1, epochs + 1), train_accs, label='Train Accuracy', color='blue')
    plt.plot(range(1, epochs + 1), test_accs, label='Test Accuracy', color='red')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.title('Training & Test Accuracy Curve')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('loss_acc_curve.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_wrong_predictions(model, test_loader, device, num_samples=5):
    """可视化错误分类的样本"""
    model.eval()
    wrong_samples = []
    true_labels = []
    pred_labels = []

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)

            # 收集错误样本
            for img, label, pred in zip(images, labels, preds):
                if label != pred:
                    wrong_samples.append(img.cpu())
                    true_labels.append(label.cpu().item())
                    pred_labels.append(pred.cpu().item())
                    if len(wrong_samples) == num_samples:
                        break
            if len(wrong_samples) == num_samples:
                break

    # 绘制错误样本
    plt.figure(figsize=(10, 4))
    for i in range(num_samples):
        plt.subplot(1, num_samples, i + 1)
        img = wrong_samples[i].squeeze().numpy()  # 去除通道维度
        plt.imshow(img, cmap='gray')
        plt.title(f'True: {true_labels[i]}\nPred: {pred_labels[i]}')
        plt.axis('off')

    plt.tight_layout()
    plt.savefig('wrong_predictions.png', dpi=300, bbox_inches='tight')
    plt.show()