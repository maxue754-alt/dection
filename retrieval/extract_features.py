import os
import torch
import numpy as np
from PIL import Image
from torchvision import models, transforms
from torchvision.models import ResNet50_Weights
from tqdm import tqdm

def get_feature_extractor(device):
    # 使用预训练的 ResNet50 模型
    model = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
    # 移除最后的全连接分类层，仅保留特征提取部分
    model = torch.nn.Sequential(*list(model.children())[:-1])
    model = model.to(device)
    model.eval()
    return model

def extract_features_from_dir(directory, model, transform, device):
    features = []
    filenames = []
    
    # 支持的图片格式
    valid_extensions = ('.jpg', '.jpeg', '.png')
    
    # 使用 os.walk 进行递归遍历，获取所有嵌套在子文件夹中的图片路径
    image_paths = []
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.lower().endswith(valid_extensions):
                # 保存完整路径以便读取图片
                image_paths.append(os.path.join(root, file))
                
    print(f"正在提取 {directory} 中的特征，共找到 {len(image_paths)} 张图片...")
    
    with torch.no_grad():
        # 用 tqdm 包裹 image_paths，并添加一个文字描述
        for img_path in tqdm(image_paths, desc="特征提取进度", unit="张"):
            # 仅保留文件名（如 'sy-123.jpg'），因为后续评估脚本是通过文件名来判断类别的
            img_name = os.path.basename(img_path)
            try:
                # 转换为RGB格式以避免灰度图维度报错
                img = Image.open(img_path).convert('RGB')
                img_tensor = transform(img).unsqueeze(0).to(device)
                
                # 前向传播提取特征
                feat = model(img_tensor)
                feat = feat.view(-1).cpu().numpy()
                
                # L2 归一化
                feat = feat / np.linalg.norm(feat)
                
                features.append(feat)
                filenames.append(img_name)
            except Exception as e:
                print(f"处理文件 {img_name} 失败: {e}")
                
    return np.array(features), np.array(filenames)

if __name__ == "__main__":
    # 配置绝对路径
    base_dir = r"D:\计算机视觉基础实验2\alldata\image_retrieval\base"
    query_dir = r"D:\计算机视觉基础实验2\alldata\image_retrieval\query"
    output_dir = r"D:\计算机视觉基础实验2\alldata\retrieval\features"
        
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用计算设备: {device}")
    
    # 定义标准的数据预处理流程（缩放、中心裁剪、转张量、标准化）
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    model = get_feature_extractor(device)

    # 提取并保存 base 特征
    base_feats, base_names = extract_features_from_dir(base_dir, model, transform, device)
    np.savez(os.path.join(output_dir, 'base_features.npz'), features=base_feats, filenames=base_names)
    
    # 提取并保存 query 特征
    query_feats, query_names = extract_features_from_dir(query_dir, model, transform, device)
    np.savez(os.path.join(output_dir, 'query_features.npz'), features=query_feats, filenames=query_names)
    
    print("特征提取完成并已保存至本地。")