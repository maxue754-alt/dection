import os
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from tqdm import tqdm


def get_finetuned_dinov2(device, weight_path):
    # 1. 加载网络结构
    model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')
    
    # # 2. 覆盖本地微调后的权重
    # if os.path.exists(weight_path):
    #     print(f"正在加载微调权重: {weight_path}")
    #     model.load_state_dict(torch.load(weight_path, map_location=device))
    # else:
    #     raise FileNotFoundError("未找到微调后的权重文件，请先运行训练脚本。")
    #由于效果不佳，所以不加载微调权重，直接使用DINOv2原始权重进行特征提取，在最后的检索阶段通过AQE来提升准确性。
    model = model.to(device)
    model.eval()
    return model

def extract_features_from_dir(directory, model, transform, device):
    features = []
    filenames = []
    valid_extensions = ('.jpg', '.jpeg', '.png')
    
    image_paths = []
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.lower().endswith(valid_extensions):
                image_paths.append(os.path.join(root, file))
                
    print(f"正在提取 {directory} 中的特征，共找到 {len(image_paths)} 张图片...")
    
    with torch.no_grad():
        for img_path in tqdm(image_paths, desc="特征提取进度", unit="张"):
            img_name = os.path.basename(img_path)
            try:
                img = Image.open(img_path).convert('RGB')
                img_tensor = transform(img).unsqueeze(0).to(device)
                
                # DINOv2 默认 forward 直接输出 [CLS] token 的特征向量
                feat = model(img_tensor).view(-1).cpu().numpy()
                
                # L2 归一化
                feat = feat / np.linalg.norm(feat)
                
                features.append(feat)
                filenames.append(img_name)
            except Exception as e:
                print(f"处理文件 {img_name} 失败: {e}")
                
    return np.array(features), np.array(filenames)

if __name__ == "__main__":
    base_dir = r"D:\计算机视觉基础实验2\alldata\image_retrieval\base"
    query_dir = r"D:\计算机视觉基础实验2\alldata\image_retrieval\query"
    output_dir = r"D:\计算机视觉基础实验2\alldata\retrieval\features"
    
    # 指定刚才微调保存的权重文件路径
    finetuned_weight_path = r"D:\计算机视觉基础实验2\alldata\retrieval\dinov2_finetuned\dinov2_contrastive.pth"
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    model = get_finetuned_dinov2(device, finetuned_weight_path)

    base_feats, base_names = extract_features_from_dir(base_dir, model, transform, device)
    np.savez(os.path.join(output_dir, 'base_features.npz'), features=base_feats, filenames=base_names)
    
    query_feats, query_names = extract_features_from_dir(query_dir, model, transform, device)
    np.savez(os.path.join(output_dir, 'query_features.npz'), features=query_feats, filenames=query_names)
    
    print("基于对比学习权重的特征提取完成。")