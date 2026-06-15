import os
import shutil
import random

def split_yolo_dataset(image_dir, label_dir, output_dir, train_ratio=0.8):
    """
    将图片和标签匹配，并按比例划分为YOLO标准格式的训练集和验证集。
    """
    # 1. 创建YOLO标准目录结构
    subdirs = ['images/train', 'images/val', 'labels/train', 'labels/val']
    for subdir in subdirs:
        os.makedirs(os.path.join(output_dir, subdir), exist_ok=True)

    supported_formats = ['.jpg', '.jpeg', '.png']
    image_files = []
    for f in os.listdir(image_dir):
        if os.path.splitext(f)[1].lower() in supported_formats:
            image_files.append(f)

    matched_data = []
    for img_file in image_files:
        base_name = os.path.splitext(img_file)[0]
        txt_file = base_name + '.txt'
        txt_path = os.path.join(label_dir, txt_file)

        if os.path.exists(txt_path):
            matched_data.append((img_file, txt_file))
        else:
            print(f"警告: 找不到图片 {img_file} 对应的标签文件。")

    # 4. 随机打乱并按比例划分
    random.seed(42) # 固定随机种子，确保每次运行划分结果一致
    random.shuffle(matched_data)

    train_size = int(len(matched_data) * train_ratio)
    train_data = matched_data[:train_size]
    val_data = matched_data[train_size:]

    # 5. 定义文件复制函数
    def copy_files(data_list, subset):
        for img_file, txt_file in data_list:
            # 复制图片到 images/train 或 images/val
            src_img = os.path.join(image_dir, img_file)
            dst_img = os.path.join(output_dir, f'images/{subset}', img_file)
            shutil.copy(src_img, dst_img)

            # 复制标签到 labels/train 或 labels/val
            src_txt = os.path.join(label_dir, txt_file)
            dst_txt = os.path.join(output_dir, f'labels/{subset}', txt_file)
            shutil.copy(src_txt, dst_txt)

    print(f"开始划分数据: 总计 {len(matched_data)} 个样本")
    print(f"分配给训练集(Train): {len(train_data)} 个")
    print(f"分配给验证集(Val): {len(val_data)} 个")

    copy_files(train_data, 'train')
    copy_files(val_data, 'val')

    print(f"数据集重组完成！已输出至: {output_dir}")

if __name__ == "__main__":
    image_directory = r"D:\计算机视觉基础实验2\alldata\object_detection\data"
    
    label_directory = r"D:\计算机视觉基础实验2\alldata\object_detection\yolo_labels"
    
    output_dataset_directory = r"D:\计算机视觉基础实验2\alldata\object_detection\YOLO_Dataset"
    
    # 执行划分，默认 80% 训练，20% 验证
    split_yolo_dataset(image_directory, label_directory, output_dataset_directory, train_ratio=0.8)