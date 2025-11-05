import torch
import torch.nn as nn

class MNIST_CNN(nn.Module):
    """基于CNN的MNIST数字识别模型"""
    def __init__(self):
        super(MNIST_CNN, self).__init__()
        # 卷积层：输入通道1（灰度图），输出通道16，卷积核3x3，步长1，padding=1
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1)
        # 池化层：2x2最大池化，步长2
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        # 卷积层：输入通道16，输出通道32，卷积核3x3，步长1，padding=1
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1)
        # 全连接层1：32*7*7（卷积+池化后的数据维度）→ 128
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        # 全连接层2：128 → 10（10个数字类别）
        self.fc2 = nn.Linear(128, 10)
        # 激活函数
        self.relu = nn.ReLU()
        # Dropout（防止过拟合）
        self.dropout = nn.Dropout(0.25)

    def forward(self, x):
        # 第一层卷积+激活+池化：(batch,1,28,28) → (batch,16,14,14)
        x = self.pool(self.relu(self.conv1(x)))
        # 第二层卷积+激活+池化：(batch,16,14,14) → (batch,32,7,7)
        x = self.pool(self.relu(self.conv2(x)))
        # 展平：(batch,32,7,7) → (batch,32*7*7)
        x = x.view(-1, 32 * 7 * 7)
        # 全连接层1+激活+Dropout：(batch,1568) → (batch,128)
        x = self.dropout(self.relu(self.fc1(x)))
        # 输出层：(batch,128) → (batch,10)
        x = self.fc2(x)
        return x

# 测试模型输出维度
if __name__ == "__main__":
    model = MNIST_CNN()
    test_input = torch.randn(64, 1, 28, 28)  # (batch_size, channel, height, width)
    test_output = model(test_input)
    print(f"模型输入维度：{test_input.shape}")
    print(f"模型输出维度：{test_output.shape}")  # 应输出 (64,10)