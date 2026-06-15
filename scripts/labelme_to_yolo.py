import os
import json
import glob
from PIL import Image

def convert_labelme_json_to_yolo_robust(json_dir, output_dir):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    json_files = glob.glob(os.path.join(json_dir, "*.json"))
    if len(json_files) == 0:
        print(f"在 {json_dir} 中没有找到 JSON 文件。")
        return

    converted_count = 0

    for json_file in json_files:
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except Exception as e:
            print(f"读取 JSON 失败，跳过文件 {json_file}: {e}")
            continue
        
        img_width = data.get('imageWidth')
        img_height = data.get('imageHeight')
        
        if not img_width or not img_height:
            img_path_jpg = json_file.replace('.json', '.jpg')
            img_path_jpeg = json_file.replace('.json', '.jpeg')
            
            if os.path.exists(img_path_jpg):
                with Image.open(img_path_jpg) as img:
                    img_width, img_height = img.size
            elif os.path.exists(img_path_jpeg):
                with Image.open(img_path_jpeg) as img:
                    img_width, img_height = img.size
            else:
                print(f"警告：{os.path.basename(json_file)} 缺失尺寸信息且找不到图片，跳过。")
                continue

        base_name = os.path.splitext(os.path.basename(json_file))[0]
        txt_filename = os.path.join(output_dir, f"{base_name}.txt")
        
        has_valid_shapes = False 
        
        with open(txt_filename, 'w', encoding='utf-8') as txt_file:
            for shape in data.get('shapes', []):
                label = str(shape.get('label', '')).strip()
                if not label:
                    continue
                
                class_id = 0
                
                points = shape.get('points')
                
                if not points or len(points) < 2:
                    continue 

                try:
                    xs = [p[0] for p in points]
                    ys = [p[1] for p in points]
                    
                    xmin, xmax = min(xs), max(xs)
                    ymin, ymax = min(ys), max(ys)
                    
                    x_center = (xmin + xmax) / 2.0 / img_width
                    y_center = (ymin + ymax) / 2.0 / img_height
                    bbox_width = (xmax - xmin) / float(img_width)
                    bbox_height = (ymax - ymin) / float(img_height)
                    
                    x_center = max(0.000001, min(0.999999, x_center))
                    y_center = max(0.000001, min(0.999999, y_center))
                    bbox_width = max(0.000001, min(1.0, bbox_width))
                    bbox_height = max(0.000001, min(1.0, bbox_height))
                    
                    txt_file.write(f"{class_id} {x_center:.6f} {y_center:.6f} {bbox_width:.6f} {bbox_height:.6f}\n")
                    has_valid_shapes = True
                    
                except Exception as e:
                    print(f"处理文件 {base_name} 的标签时出现异常: {e}")
                    continue

        if has_valid_shapes:
            converted_count += 1
        else:
            os.remove(txt_filename)

    print(f"\n转换完成！成功生成了 {converted_count} 个标注文件。所有的文字框均已统一分配为类别 ID 0。")

if __name__ == "__main__":
    input_json_directory = r"D:\计算机视觉基础实验2\alldata\object_detection\data"
    output_txt_directory = r"D:\计算机视觉基础实验2\alldata\object_detection\yolo_labels"
    
    convert_labelme_json_to_yolo_robust(input_json_directory, output_txt_directory)