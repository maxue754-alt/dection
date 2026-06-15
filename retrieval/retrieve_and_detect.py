import os
import re
import cv2
import numpy as np
import torch
from datetime import datetime
from ultralytics import YOLO

def get_label_from_filename(filename):
    """
    根据文件名前缀获取类别标签。
    例如 'nm-12345.jpg' 会返回 'nm'
    """
    filename = filename.lower()
    if '-' in filename:
        return filename.split('-')[0]
    return 'distractor'

def retrieve_and_detect_top10(query_key="nm2"):
    """
    根据给定的地标代号和位次（如 'nm2' 代表南门第二张图），
    应用 AQE 检索 Top-10 相似图片，并在带时间戳的文件夹中执行文字检测与保存，
    最后将 10 张结果图拼接为一张大图用于实验报告。
    """
    # 1. 路径配置
    features_dir = r"D:\计算机视觉基础实验2\alldata\retrieval\features"
    base_img_dir = r"D:\计算机视觉基础实验2\alldata\image_retrieval\base"
    query_img_dir = r"D:\计算机视觉基础实验2\alldata\image_retrieval\query"
    
    # 显式指向训练生成的最佳权重文件夹
    yolo_weight_path = r"D:\计算机视觉基础实验2\scripts\runs\detect\text_detection\yolov8_run1-3\weights\best.pt"
    output_base_dir = r"D:\计算机视觉基础实验2\alldata\retrieval\top10_detection_results"

    # 2. 加载检索特征库
    print("正在加载检索特征库...")
    base_data = np.load(os.path.join(features_dir, 'base_features.npz'))
    query_data = np.load(os.path.join(features_dir, 'query_features.npz'))
    
    base_feats, base_names = base_data['features'], base_data['filenames']
    query_feats, query_names = query_data['features'], query_data['filenames']
    
    # 3. 解析输入的 query_key
    match = re.match(r"([a-zA-Z]+)(\d+)", query_key)
    if not match:
        print(f"错误：输入格式 '{query_key}' 不合法，请使用类似 'nm2' 或 'sjz1' 的格式。")
        return
        
    prefix, idx_str = match.groups()
    target_idx = int(idx_str) - 1  
    
    matched_query_indices = [
        i for i, name in enumerate(query_names)
        if get_label_from_filename(name) == prefix.lower()
    ]
    
    if not matched_query_indices:
        print(f"错误：在验证集特征库中未找到属于地标 '{prefix}' 的任何图片。")
        return
        
    if target_idx < 0 or target_idx >= len(matched_query_indices):
        print(f"错误：索引越界。地标 '{prefix}' 在验证集中共有 {len(matched_query_indices)} 张图，请求的索引超出了范围。")
        return
        
    
    real_query_idx = matched_query_indices[target_idx]
    q_feat = query_feats[real_query_idx]
    q_name = query_names[real_query_idx]
    
    print(f"成功匹配查询图片 (地标: {prefix.upper()}, 验证集第 {idx_str} 张): {q_name}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(output_base_dir, f"{query_key}_{timestamp}")
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    print(f"本次检测图表将全部保存至: {output_dir}")

    print("正在加载文字检测模型...")
    yolo_model = YOLO(yolo_weight_path)

    query_full_path = None
    for root, dirs, files in os.walk(query_img_dir):
        if q_name in files:
            query_full_path = os.path.join(root, q_name)
            break

    if query_full_path:
        q_results = yolo_model(query_full_path, conf=0.395, verbose=False)
        q_box_count = len(q_results[0].boxes)
        print(f"  [Query] 处理查询图片: {q_name} -> 成功检出 {q_box_count} 个文字框")
        
        q_plotted_img = q_results[0].plot()
        q_save_name = f"00_Query_{q_name}"
        if not q_save_name.lower().endswith(('.jpg', '.jpeg', '.png')):
            q_save_name += '.jpg'
        q_save_path = os.path.join(output_dir, q_save_name)
        
        is_success, im_buf = cv2.imencode('.jpg', q_plotted_img)
        if is_success:
            im_buf.tofile(q_save_path)
        else:
            print(f"  [Query] 错误: 查询图片 {q_name} 编码保存失败。")
    else:
        print(f"  [Query] 警告: 未在硬盘中找到查询图片文件 {q_name}")

    print("正在执行 AQE 查询扩展特征融合...")
    initial_similarities = np.dot(base_feats, q_feat)
    initial_sorted_indices = np.argsort(initial_similarities)[::-1]
    
    aqe_k = 5
    top_k_feats = base_feats[initial_sorted_indices[:aqe_k]]
    
    expanded_feat = np.mean(np.vstack((q_feat, top_k_feats)), axis=0)
    expanded_feat = expanded_feat / np.linalg.norm(expanded_feat)
    
    final_similarities = np.dot(base_feats, expanded_feat)
    final_sorted_indices = np.argsort(final_similarities)[::-1]
    
    top_10_indices = final_sorted_indices[:10]
    top_10_names = base_names[top_10_indices]
    
    # 8. 对 Top-10 图片进行逐一预测与可视化保存，并收集图像用于拼接
    print("开始执行检索结果的文字检测与绘图...")
    collected_imgs = []  # 用于收集这 10 张图的列表
    
    for rank, img_name in enumerate(top_10_names, start=1):
        img_full_path = None
        for root, dirs, files in os.walk(base_img_dir):
            if img_name in files:
                img_full_path = os.path.join(root, img_name)
                break
                
        if not img_full_path:
            print(f"  [Rank {rank:02d}] 警告: 未在硬盘中找到图片文件 {img_name}")
            continue
            
        results = yolo_model(img_full_path, conf=0.362, verbose=False)
        box_count = len(results[0].boxes)
        
        print(f"  [Rank {rank:02d}] 处理图片: {img_name} -> 成功检出 {box_count} 个文字框")
        
        plotted_img = results[0].plot()
        collected_imgs.append((rank, plotted_img))
        
        save_name = f"Rank{rank:02d}_{img_name}"
        if not save_name.lower().endswith(('.jpg', '.jpeg', '.png')):
            save_name += '.jpg'
        save_path = os.path.join(output_dir, save_name)
        
        is_success, im_buf = cv2.imencode('.jpg', plotted_img)
        if is_success:
            im_buf.tofile(save_path)
        else:
            print(f"  [Rank {rank:02d}] 错误: 图片 {img_name} 编码保存失败。")
            
    print("正在生成 Top-10 结果拼接图...")
    target_w, target_h = 400, 300  
    processed_imgs = []
    
    for rank, img in collected_imgs:
        img_resized = cv2.resize(img, (target_w, target_h))
        cv2.putText(img_resized, f"Rank {rank}", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)
        processed_imgs.append(img_resized)
        
    while len(processed_imgs) < 10:
        blank_img = np.zeros((target_h, target_w, 3), dtype=np.uint8) + 255
        processed_imgs.append(blank_img)
        
    row1_img = np.hstack(processed_imgs[:5])
    row2_img = np.hstack(processed_imgs[5:10])
    final_grid_img = np.vstack((row1_img, row2_img))
    
    # 导出拼接大图
    grid_save_path = os.path.join(output_dir, f"Top10_Grid_汇总图_{query_key}.jpg")
    is_success, im_buf = cv2.imencode('.jpg', final_grid_img)
    if is_success:
        im_buf.tofile(grid_save_path)
        print(f"拼接图已成功保存: {grid_save_path}")
    else:
        print("拼接图编码保存失败。")
        
    print(f"\n全部流程结束！经过 AQE 增强检索后的 Top-10 文字检测图及汇总大图已输出至文件夹:\n{output_dir}")

if __name__ == "__main__":
    retrieve_and_detect_top10(query_key="kx2")