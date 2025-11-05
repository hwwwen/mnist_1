import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import os
from model import MNIST_CNN
from utils import plot_loss_acc, plot_wrong_predictions
# main.py开头的导入部分，新增以下代码
import matplotlib.pyplot as plt
# -------------------------- 超参数设置 --------------------------
BATCH_SIZE = 64
EPOCHS = 10
LEARNING_RATE = 0.001
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')  # 自动选择GPU/CPU
MODEL_SAVE_PATH = 'saved_model/mnist_cnn.pth'


# -------------------------- 数据加载与预处理 --------------------------
def load_data():
    # 数据预处理：转为张量+标准化（MNIST均值=0.1307，标准差=0.3081）
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    # 加载MNIST数据集（自动下载到./data目录）
    train_dataset = datasets.MNIST(
        root='./data', train=True, download=True, transform=transform
    )
    test_dataset = datasets.MNIST(
        root='./data', train=False, download=True, transform=transform
    )
    # 创建DataLoader（批处理+打乱）
    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2
    )
    test_loader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2
    )
    print(f"训练集样本数：{len(train_dataset)}")
    print(f"测试集样本数：{len(test_dataset)}")
    print(f"使用设备：{DEVICE}")
    return train_loader, test_loader


# -------------------------- 模型训练 --------------------------
def train_model(model, train_loader, criterion, optimizer, epoch):
    model.train()  # 训练模式（启用Dropout、BatchNorm更新）
    train_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(train_loader):
        # 数据移至目标设备
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        # 梯度清零
        optimizer.zero_grad()
        # 前向传播
        outputs = model(images)
        loss = criterion(outputs, labels)
        # 反向传播+参数更新
        loss.backward()
        optimizer.step()
        # 统计损失和准确率
        train_loss += loss.item() * images.size(0)  # 累计批次损失
        _, preds = torch.max(outputs, 1)  # 获取预测类别（概率最大的索引）
        total += labels.size(0)
        correct += (preds == labels).sum().item()
        # 打印批次进度
        if (batch_idx + 1) % 100 == 0:
            print(f'Epoch [{epoch + 1}/{EPOCHS}], Batch [{batch_idx + 1}/{len(train_loader)}], Loss: {loss.item():.4f}')
    # 计算epoch平均损失和准确率
    avg_loss = train_loss / total
    accuracy = 100 * correct / total
    return avg_loss, accuracy

# -------------------------- 模型评估 --------------------------
def evaluate_model(model, test_loader, criterion):
    model.eval()  # 评估模式（禁用Dropout、固定BatchNorm）
    test_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():  # 关闭梯度计算，加速推理
        for images, labels in test_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            # 前向传播
            outputs = model(images)
            loss = criterion(outputs, labels)
            # 统计损失和准确率
            test_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (preds == labels).sum().item()
    # 计算平均损失和准确率
    avg_loss = test_loss / total
    accuracy = 100 * correct / total
    print(f'Test Loss: {avg_loss:.4f}, Test Accuracy: {accuracy:.2f}%')
    return avg_loss, accuracy


# -------------------------- 模型保存与加载 --------------------------
def save_model(model, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(model.state_dict(), path)  # 保存模型参数（推荐方式）
    print(f"模型已保存至：{path}")


def load_trained_model(model_path):
    model = MNIST_CNN().to(DEVICE)
#model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.load_state_dict(torch.load(model_path, map_location=DEVICE, weights_only=True))
    model.eval()
    print(f"模型已从：{model_path} 加载")
    return model


# -------------------------- 单张图片推理示例 --------------------------
def infer_single_image(model, image_path):
    # 图片预处理（与训练时一致）
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),  # 转为灰度图
        transforms.Resize((28, 28)),  # 缩放至28x28
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    from PIL import Image
    img = Image.open(image_path).convert('L')  # 读取图片并转为灰度
    img_tensor = transform(img).unsqueeze(0).to(DEVICE)  # 增加batch维度

    model.eval()
    with torch.no_grad():
        output = model(img_tensor)
        _, pred = torch.max(output, 1)

    # 可视化图片和预测结果
    plt.figure(figsize=(4, 4))
    plt.imshow(img, cmap='gray')
    plt.title(f'Predicted Digit: {pred.item()}')
    plt.axis('off')
    plt.show()
    return pred.item()


# -------------------------- 主函数 --------------------------
if __name__ == "__main__":
    # 1. 加载数据
    train_loader, test_loader = load_data()

    # 2. 初始化模型、损失函数、优化器
    model = MNIST_CNN().to(DEVICE)
    criterion = nn.CrossEntropyLoss()  # 交叉熵损失（适合多分类）
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)  # Adam优化器

    # 3. 训练过程记录
    train_losses = []
    train_accs = []
    test_losses = []
    test_accs = []

    # 4. 迭代训练与评估
    print("开始训练...")
    for epoch in range(EPOCHS):
        print(f"\n===== Epoch {epoch + 1}/{EPOCHS} =====")
        train_loss, train_acc = train_model(model, train_loader, criterion, optimizer, epoch)
        test_loss, test_acc = evaluate_model(model, test_loader, criterion)

        # 记录结果
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        test_losses.append(test_loss)
        test_accs.append(test_acc)

    # 5. 结果可视化
    plot_loss_acc(train_losses, train_accs, test_losses, test_accs, EPOCHS)
    plot_wrong_predictions(model, test_loader, DEVICE, num_samples=5)

    # 6. 保存模型
    save_model(model, MODEL_SAVE_PATH)

    # 7. 加载模型并推理（示例）
    #trained_model = load_trained_model(MODEL_SAVE_PATH)
    #infer_single_image(trained_model, "D:\\ANAConda\\envs\\myenv\\123.jpg")