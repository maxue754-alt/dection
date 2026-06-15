import os
import re
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import cv2

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def get_label_from_filename(filename):
    """
    根据文件名前缀获取类别标签。
    """
    filename = filename.lower()
    if '-' in filename:
        return filename.split('-')[0]
    return 'distractor'

def plot_and_save_combined_metrics(class_results_baseline, class_results_aqe, output_dir, valid_landmarks):
    """
    将有无 AQE 的指标绘制在同一张图表上，方便直接对比分析，并返回保存的图片路径列表供后续拼接
    """
    saved_paths = []
    
    for label in valid_landmarks:
        if label not in class_results_baseline or label not in class_results_aqe:
            continue
            
        # 提取基线 (Baseline) 数据
        metrics_base = class_results_baseline[label]
        if len(metrics_base[20]) == 0:
            continue
            
        avg_p20_base = np.mean(metrics_base[20])
        avg_p40_base = np.mean(metrics_base[40])
        avg_p60_base = np.mean(metrics_base[60])
        
        # 提取 AQE 增强数据
        metrics_aqe = class_results_aqe[label]
        avg_p20_aqe = np.mean(metrics_aqe[20])
        avg_p40_aqe = np.mean(metrics_aqe[40])
        avg_p60_aqe = np.mean(metrics_aqe[60])
        
        # 绘图数据配置
        x_labels = ['P@20', 'P@40', 'P@60']
        y_base = [avg_p20_base, avg_p40_base, avg_p60_base]
        y_aqe = [avg_p20_aqe, avg_p40_aqe, avg_p60_aqe]
        
        x = np.arange(len(x_labels))  
        width = 0.35  
        
        plt.figure(figsize=(10, 6))
        
        bars_base = plt.bar(x - width/2, y_base, width, label='无 AQE 基线', color='#4C72B0')
        bars_aqe = plt.bar(x + width/2, y_aqe, width, label='应用 AQE', color='#55A868')
        
        # 图表基础设置
        plt.title(f'Landmark: {label.upper()} 的图像检索性能 P@K 对比 (AQE 效果分析)', fontsize=14)
        plt.ylabel('Precision', fontsize=12)
        plt.xticks(x, x_labels, fontsize=11)
        plt.ylim(0, 1.1)  # 指标上限
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        plt.legend(fontsize=11, loc='upper right')
        
        for bar in bars_base:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                     f'{height:.4f}', ha='center', va='bottom', fontsize=10)
        
        for bar in bars_aqe:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                     f'{height:.4f}', ha='center', va='bottom', fontsize=10)
                     
        save_path = os.path.join(output_dir, f'P_at_K_{label}_Comparison.png')
        # bbox_inches='tight' 确保坐标轴标签不被截断
        plt.savefig(save_path, bbox_inches='tight')
        plt.close()
        
        saved_paths.append(save_path)
        
    return saved_paths

def create_summary_grid(plot_paths, output_dir):
    """
    将所有单张柱状图拼接为一张网格大图
    """
    if not plot_paths:
        print("未生成任何图表，跳过拼接步骤。")
        return
        
    print("正在生成柱状图汇总大图...")
    
    imgs = [cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR) for p in plot_paths]
    
    target_h, target_w = imgs[0].shape[:2]
    processed_imgs = [cv2.resize(img, (target_w, target_h)) for img in imgs]
    
    cols = 3
    rows = int(np.ceil(len(processed_imgs) / cols))
    
    while len(processed_imgs) < rows * cols:
        blank = np.full((target_h, target_w, 3), 255, dtype=np.uint8)
        processed_imgs.append(blank)
        
    row_imgs = []
    for i in range(rows):
        row_imgs.append(np.hstack(processed_imgs[i*cols : (i+1)*cols]))
        
    final_grid = np.vstack(row_imgs)
    
    grid_save_path = os.path.join(output_dir, "All_Metrics_Grid_汇总对比图.png")
    cv2.imencode('.png', final_grid)[1].tofile(grid_save_path)
    print(f"拼接完成！汇总大图已保存至: {grid_save_path}")

def evaluate_retrieval(features_dir, output_base_dir):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    main_output_dir = os.path.join(output_base_dir, f"Evaluation_Comparison_{timestamp}")
    os.makedirs(main_output_dir, exist_ok=True)
    
    print(f"本次评估结果对比图将保存在: {main_output_dir}")

    # 2. 加载特征文件
    print("正在加载特征文件...")
    base_data = np.load(os.path.join(features_dir, 'base_features.npz'))
    query_data = np.load(os.path.join(features_dir, 'query_features.npz'))
    
    base_feats, base_names = base_data['features'], base_data['filenames']
    query_feats, query_names = query_data['features'], query_data['filenames']
    
    base_labels = np.array([get_label_from_filename(f) for f in base_names])
    k_values = [20, 40, 60]
    
    class_results_baseline = {}
    class_results_aqe = {}

    print("正在同时进行基线与 AQE 增强检索的相似度计算...")
    for i in range(len(query_feats)):
        q_feat = query_feats[i]
        q_name = query_names[i]
        q_label = get_label_from_filename(q_name)
        
        if q_label not in class_results_baseline:
            class_results_baseline[q_label] = {20: [], 40: [], 60: []}
            class_results_aqe[q_label] = {20: [], 40: [], 60: []}
            
        # --- 计算基线 (无 AQE) ---
        initial_similarities = np.dot(base_feats, q_feat)
        initial_sorted_indices = np.argsort(initial_similarities)[::-1]
        
        # --- 计算 AQE ---
        aqe_k = 5
        top_k_feats = base_feats[initial_sorted_indices[:aqe_k]]
        expanded_feat = np.mean(np.vstack((q_feat, top_k_feats)), axis=0)
        expanded_feat = expanded_feat / np.linalg.norm(expanded_feat)
        final_similarities = np.dot(base_feats, expanded_feat)
        final_sorted_indices = np.argsort(final_similarities)[::-1]
        
        top_60_labels_baseline = base_labels[initial_sorted_indices[:60]]
        top_60_labels_aqe = base_labels[final_sorted_indices[:60]]
        
        relevant_flags_baseline = (top_60_labels_baseline == q_label)
        relevant_flags_aqe = (top_60_labels_aqe == q_label)
        
        for k in k_values:
            class_results_baseline[q_label][k].append(np.sum(relevant_flags_baseline[:k]) / k)
            class_results_aqe[q_label][k].append(np.sum(relevant_flags_aqe[:k]) / k)

    print("评估计算完成，正在生成合并图表...")
    
    valid_landmarks = ['sy', 'tsg', 'nm', 'ty', 'sjz', 'zx', 'mh', 'mhb', 'fhy', 'yf', 'jx', 'kx', 'yk']
    
    generated_plot_paths = plot_and_save_combined_metrics(
        class_results_baseline, class_results_aqe, main_output_dir, valid_landmarks
    )

  
    create_summary_grid(generated_plot_paths, main_output_dir)

    print("所有评估数据处理完毕！")

if __name__ == "__main__":
    features_directory = r"D:\计算机视觉基础实验2\alldata\retrieval\features"
    output_plots_directory = r"D:\计算机视觉基础实验2\alldata\retrieval\outputs"
    
    evaluate_retrieval(features_directory, output_plots_directory)