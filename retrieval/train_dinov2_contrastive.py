import os
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from torch.optim import AdamW
from tqdm import tqdm


class ContrastiveDataset(Dataset):
    def __init__(self, directory):
        self.image_paths = []
        valid_extensions = ('.jpg', '.jpeg', '.png')
        for root, dirs, files in os.walk(directory):
            for file in files:
                if file.lower().endswith(valid_extensions):
                    self.image_paths.append(os.path.join(root, file))
        
        self.transform = transforms.Compose([
            transforms.RandomResizedCrop(224, scale=(0.75, 1.0)), 
            transforms.RandomApply([transforms.ColorJitter(0.3, 0.3, 0.3, 0.1)], p=0.8),
            transforms.RandomGrayscale(p=0.2),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        try:
            image = Image.open(img_path).convert("RGB")
            # 对同一张图片生成两个不同的视图
            view1 = self.transform(image)
            view2 = self.transform(image)
            return view1, view2
        except Exception:
            return self.__getitem__((idx + 1) % len(self))

def info_nce_loss(features1, features2, temperature=0.1):
    batch_size = features1.size(0)
    features = torch.cat([features1, features2], dim=0)
    features = F.normalize(features, dim=1)
    
    sim_matrix = torch.matmul(features, features.T) / temperature
    
    min_value = torch.finfo(sim_matrix.dtype).min
    sim_matrix.fill_diagonal_(min_value) 
    
    labels = torch.cat([
        torch.arange(batch_size) + batch_size, 
        torch.arange(batch_size)
    ]).to(features1.device)
    
    loss = F.cross_entropy(sim_matrix, labels)
    return loss

def main():
    base_dir = r"D:\计算机视觉基础实验2\alldata\image_retrieval\base"
    save_dir = r"D:\计算机视觉基础实验2\alldata\retrieval\dinov2_finetuned"
    
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    dataset = ContrastiveDataset(base_dir)
    # drop_last=True 确保最后批次样本数一致，避免损失计算维度报错
    dataloader = DataLoader(dataset, batch_size=24, shuffle=True, num_workers=4, drop_last=True)

    print("加载 DINOv2 预训练模型结构与权重...")
    model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')
    model = model.to(device)

    for param in model.parameters():
        param.requires_grad = False
    # 解冻最后 3 层 block 和 norm 层
    for param in model.blocks[-3:].parameters():
        param.requires_grad = True
    for param in model.norm.parameters():
        param.requires_grad = True

    optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-6)
    
    scaler = torch.amp.GradScaler('cuda')
    
    accumulation_steps = 4 # 模拟 batch_size = 24 * 4 = 96
    
    model.train()
    epochs = 20 

    for epoch in range(epochs):
        total_loss = 0
        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}")
        
        optimizer.zero_grad() # 在循环外清零
        
        for i, (view1, view2) in enumerate(progress_bar):
            view1, view2 = view1.to(device), view2.to(device)
            
            with torch.amp.autocast('cuda'):
                feat1 = model(view1)
                feat2 = model(view2)
                loss = info_nce_loss(feat1, feat2) / accumulation_steps
            
        
            scaler.scale(loss).backward()
            
            # 只有达到累积步数才更新参数
            if (i + 1) % accumulation_steps == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
            
            total_loss += loss.item() * accumulation_steps
            progress_bar.set_postfix({"Loss": f"{loss.item() * accumulation_steps:.4f}"})
            
        print(f"Epoch {epoch+1} 结束, 平均 Loss: {total_loss / len(dataloader):.4f}")

    print("训练结束，正在保存模型权重...")
    torch.save(model.state_dict(), os.path.join(save_dir, "dinov2_contrastive.pth"))

if __name__ == "__main__":
    main()