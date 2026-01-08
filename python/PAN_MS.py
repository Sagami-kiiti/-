import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import rasterio
from tqdm import tqdm

# 设置设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class SAMLoss(nn.Module):
    """
    光谱角映射损失函数 (Spectral Angle Mapper Loss)
    计算预测光谱向量与真实光谱向量之间的角度余弦值，角度越小越相似
    """
    def __init__(self, eps=1e-8):
        super(SAMLoss, self).__init__()
        self.eps = eps  # 防止分母为0

    def forward(self, pred, target):
        """
        参数:
            pred: 预测的多光谱图像 (batch_size, 8, H, W)
            target: 真实的多光谱图像 (batch_size, 8, H, W)
        返回:
            sam_loss: 平均光谱角损失
        """
        # 将维度从 (B, C, H, W) 转换为 (B, H*W, C) - 展平空间维度，保留光谱维度
        batch_size, channels, h, w = pred.shape
        pred_flat = pred.permute(0, 2, 3, 1).reshape(batch_size, h*w, channels)  # (B, N, C)
        target_flat = target.permute(0, 2, 3, 1).reshape(batch_size, h*w, channels)  # (B, N, C)
        
        # 计算向量点积
        dot_product = torch.sum(pred_flat * target_flat, dim=-1)  # (B, N)
        
        # 计算预测向量和真实向量的L2范数
        pred_norm = torch.norm(pred_flat, dim=-1, p=2)  # (B, N)
        target_norm = torch.norm(target_flat, dim=-1, p=2)  # (B, N)
        
        # 计算余弦相似度（避免分母为0）
        cos_theta = dot_product / (pred_norm * target_norm + self.eps)
        # 限制余弦值范围在[-1,1]（数值误差可能导致超出）
        cos_theta = torch.clamp(cos_theta, -1.0 + self.eps, 1.0 - self.eps)
        
        # 计算光谱角（弧度）并求平均作为损失
        sam_angle = torch.arccos(cos_theta)  # (B, N)
        sam_loss = torch.mean(sam_angle)  # 全局平均
        
        return sam_loss

# -------------------------- 1. 数据加载类 --------------------------
class RemoteSensingDataset(Dataset):
    """
    遥感影像数据集类，加载配对的全色和多光谱图像
    """
    def __init__(self, data_dir, transform=None):
        self.data_dir = data_dir
        self.transform = transform
        # 获取所有配对的图像文件
        self.pan_files = []
        self.mul_files = [] 
        
        # 遍历目录，匹配PAN和MUL文件
        for file in os.listdir(data_dir):
            if file.endswith('_pan.tif'):
                # 提取前缀，匹配对应的多光谱文件
                prefix = file.replace('_pan.tif', '')
                mul_file = f"{prefix}_mul.tif"
                if os.path.exists(os.path.join(data_dir, mul_file)):
                    self.pan_files.append(os.path.join(data_dir, file))
                    self.mul_files.append(os.path.join(data_dir, mul_file))
        
        assert len(self.pan_files) == len(self.mul_files), "PAN和MUL文件数量不匹配"
        print(f"共加载 {len(self.pan_files)} 对图像")

    def __len__(self):
        return len(self.pan_files)

    def __getitem__(self, idx):
        # 读取全色图像 (单波段, 32x32)
        with rasterio.open(self.pan_files[idx]) as src:
            pan = src.read(1).astype(np.float32)  # (32, 32)
            # 归一化到[0,1]
            pan = (pan - pan.min()) / (pan.max() - pan.min() + 1e-8)
            pan = np.expand_dims(pan, axis=0)  # (1, 32, 32)
        
        # 读取多光谱图像 (8波段, 32x32)
        with rasterio.open(self.mul_files[idx]) as src:
            mul = src.read().astype(np.float32)  # (8, 32, 32)
            # 归一化到[0,1]
            mul = (mul - mul.min()) / (mul.max() - mul.min() + 1e-8)
        
        # 数据变换
        if self.transform:
            pan = self.transform(pan)
            mul = self.transform(mul)
        
        return torch.from_numpy(pan), torch.from_numpy(mul)

# -------------------------- 2. 带空洞卷积的光谱学习模型 --------------------------
class AtrousSpectralFusionNet(nn.Module):
    """
    基于空洞卷积的光谱学习融合网络
    输入：单波段全色图像 (1, 32, 32)
    输出：8波段多光谱图像 (8, 32, 32)
    """
    def __init__(self, in_channels=1, out_channels=8, base_channels=64):
        super(AtrousSpectralFusionNet, self).__init__()
        
        # 编码器：使用不同膨胀率的空洞卷积提取多尺度特征
        self.encoder = nn.Sequential(
            # 普通卷积层 - 特征提取
            nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            
            # 空洞卷积层1 (膨胀率=2) - 扩大感受野
            nn.Conv2d(base_channels, base_channels*2, kernel_size=3, padding=2, dilation=2),
            nn.BatchNorm2d(base_channels*2),
            nn.ReLU(inplace=True),
            
            # 空洞卷积层2 (膨胀率=4) - 进一步扩大感受野
            nn.Conv2d(base_channels*2, base_channels*4, kernel_size=3, padding=4, dilation=4),
            nn.BatchNorm2d(base_channels*4),
            nn.ReLU(inplace=True),
            
            # 空洞卷积层3 (膨胀率=8) - 最大感受野
            nn.Conv2d(base_channels*4, base_channels*2, kernel_size=3, padding=8, dilation=8),
            nn.BatchNorm2d(base_channels*2),
            nn.ReLU(inplace=True)
        )
        
        # 解码器：恢复空间分辨率并映射到8波段
        self.decoder = nn.Sequential(
            nn.Conv2d(base_channels*2, base_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            
            # 输出层：映射到8个光谱波段
            nn.Conv2d(base_channels, out_channels, kernel_size=1, padding=0),
            nn.Sigmoid()  # 确保输出在[0,1]范围内，与归一化的输入匹配
        )

    def forward(self, x):
        # x: (batch_size, 1, 32, 32)
        features = self.encoder(x)  # (batch_size, 128, 32, 32)
        output = self.decoder(features)  # (batch_size, 8, 32, 32)
        return output

# -------------------------- 3. 训练函数 --------------------------
def train_model(data_dir, epochs=100, batch_size=16, lr=1e-4):
    """
    自监督训练模型
    """
    # 1. 加载数据
    dataset = RemoteSensingDataset(data_dir)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    
    # 2. 初始化模型、损失函数、优化器
    model = AtrousSpectralFusionNet().to(device)
    # 损失函数：MSE (适用于自监督学习，匹配光谱特征)
    criterion = SAMLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    # 学习率调度器
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
    
    # 3. 训练过程
    model.train()
    best_loss = float('inf')
    best_params = None
    
    for epoch in range(epochs):
        running_loss = 0.0
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}")
        
        for pan_batch, mul_batch in pbar:
            pan_batch = pan_batch.to(device)  # (batch, 1, 32, 32)
            mul_batch = mul_batch.to(device)  # (batch, 8, 32, 32)
            
            # 前向传播
            outputs = model(pan_batch)  # (batch, 8, 32, 32)
            loss = criterion(outputs, mul_batch)
            
            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * pan_batch.size(0)
            pbar.set_postfix({"batch_loss": loss.item()})
        
        # 计算epoch平均损失
        epoch_loss = running_loss / len(dataset)
        scheduler.step(epoch_loss)
        
        print(f"Epoch {epoch+1} 平均损失: {epoch_loss:.6f}, 当前学习率: {optimizer.param_groups[0]['lr']:.6f}")
        
        # 保存最优参数
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            best_params = model.state_dict()
            torch.save(best_params, "best_spectral_fusion_model.pth")
            print(f"保存最优模型，损失: {best_loss:.6f}")
    
    print(f"训练完成！最优损失: {best_loss:.6f}")
    return model, best_params

# -------------------------- 4. 融合图像生成函数 --------------------------
def generate_fused_image(pan_path, model_path, output_path, device=None):
    """
    使用训练好的模型生成800×800（或任意尺寸）的高分辨率融合图像
    参数：
        pan_path: 输入全色图像路径 (.tif)
        model_path: 训练好的模型参数路径 (.pth)
        output_path: 融合图像输出路径 (.tif)
        device: 计算设备 (默认自动选择GPU/CPU)
    返回：
        fused_array: 生成的8波段融合图像数组 (8, H, W)
    """
    # 1. 设备配置
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 2. 加载并初始化模型（关键：移除尺寸限制，支持任意H×W输入）
    model = AtrousSpectralFusionNet().to(device)
    # 加载训练好的参数（训练时基于32×32，推理时可处理任意尺寸）
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()  # 切换到评估模式，禁用BatchNorm/Dropout的训练行为

    # 3. 读取全色图像（支持任意尺寸，这里主要处理800×800）
    with rasterio.open(pan_path) as src:
        # 获取原始图像信息
        pan_array = src.read(1).astype(np.float32)  # (H, W) - 800×800
        pan_meta = src.meta.copy()  # 保留原始地理元数据
        pan_crs = src.crs
        pan_transform = src.transform
        
        # 获取图像的最大/最小值（用于后续反归一化）
        pan_min = pan_array.min()
        pan_max = pan_array.max()
        
        # 4. 图像预处理（适配模型输入）
        # 归一化到[0,1]（与训练时的预处理保持一致）
        pan_normalized = (pan_array - pan_min) / (pan_max - pan_min + 1e-8)
        # 增加维度：(H, W) → (1, H, W) → (1, 1, H, W)（batch, channel, H, W）
        pan_tensor = torch.from_numpy(pan_normalized).unsqueeze(0).unsqueeze(0)
        pan_tensor = pan_tensor.to(device, dtype=torch.float32)

    # 5. 模型推理（核心：处理800×800大尺寸图像）
    with torch.no_grad():  # 禁用梯度计算，节省内存和计算资源
        fused_tensor = model(pan_tensor)  # (1, 8, H, W)
        # 转换为numpy数组并去除batch维度：(1,8,H,W) → (8,H,W)
        fused_normalized = fused_tensor.cpu().numpy().squeeze(0)

    # 6. 后处理：反归一化到原始全色图像的数值范围
    fused_array = fused_normalized * (pan_max - pan_min) + pan_min
    fused_array = fused_array.astype(np.float32)  # 保持精度

    # 7. 保存融合图像（保留遥感影像的地理信息）
    # 更新元数据：通道数改为8，尺寸改为当前图像尺寸，数据类型为float32
    pan_meta.update({
        "count": 8,  # 8个光谱波段
        "height": fused_array.shape[1],  # H（800）
        "width": fused_array.shape[2],   # W（800）
        "dtype": "float32",
        "crs": pan_crs,
        "transform": pan_transform
    })

    # 写入TIFF文件
    with rasterio.open(output_path, 'w', **pan_meta) as dst:
        dst.write(fused_array)  # 直接写入8波段数组

    print(f"✅ 融合图像已保存至: {output_path}")
    print(f"📊 融合图像尺寸: {fused_array.shape[1]}×{fused_array.shape[2]}, 波段数: {fused_array.shape[0]}")
    
    return fused_array

# -------------------------- 主函数 --------------------------
if __name__ == "__main__":
# =============================================================================
#     # 配置参数
#     DATA_DIR = r"D:\Archive\memo\遥感图像融合\空谱融合降尺度数据集\训练数据集\train_data\train"  # 训练数据目录（包含xxx_pan.tif和xxx_mul.tif）
#     EPOCHS = 200
#     BATCH_SIZE = 16
#     LEARNING_RATE = 1e-4
#     
#     # 1. 训练模型
#     model, best_params = train_model(DATA_DIR, EPOCHS, BATCH_SIZE, LEARNING_RATE)
# =============================================================================
    
    # 2. 示例：生成融合图像
    # 替换为你的全色图像路径
    PAN_IMAGE_PATH = r"D:\Archive\memo\遥感图像融合\空谱融合降尺度数据集\真实测试图片\PAN_cut_800\M0-1_pan.tif"
    OUTPUT_PATH = "./fused_image_SAM.tif"
    generate_fused_image(PAN_IMAGE_PATH, "best_spectral_fusion_model.pth", OUTPUT_PATH)
