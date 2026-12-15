# import os
# import cv2
# import numpy as np
# from pathlib import Path
# import re

# def natural_sort_key(s):
#     """自然排序键函数"""
#     return [int(c) if c.isdigit() else c.lower() for c in re.split('([0-9]+)', s)]

# def get_number_from_filename(filename, pattern):
#     """从文件名中提取数字"""
#     if pattern == 'a' or pattern == 'c':
#         # x_pred.png 格式
#         match = re.search(r'(\d+)_pred\.png', filename)
#     elif pattern == 'b':
#         # mask_y.png 格式
#         match = re.search(r'mask_(\d+)\.png', filename)
#     elif pattern == 'image':
#         # x.jpg 格式
#         match = re.search(r'(\d+)\.jpg', filename)
#     elif pattern == 'gt':
#         # x.png 格式
#         match = re.search(r'(\d+)\.png', filename)
#     else:
#         return None
    
#     if match:
#         return int(match.group(1))
#     return None

# def get_sorted_files(folder_path, pattern):
#     """获取文件夹中的所有文件，并按数字排序后返回（只返回文件名，不返回数字）"""
#     folder = Path(folder_path)
#     if not folder.exists():
#         raise ValueError(f"文件夹不存在: {folder_path}")
    
#     files_with_nums = []
#     for file_path in folder.iterdir():
#         if file_path.is_file():
#             num = get_number_from_filename(file_path.name, pattern)
#             if num is not None:
#                 files_with_nums.append((num, file_path))
    
#     # 按数字排序
#     files_with_nums.sort(key=lambda x: x[0])
#     # 只返回文件路径列表（按排序顺序）
#     return [file_path for _, file_path in files_with_nums]

# def load_image(image_path, target_size=None):
#     """加载RGB图片"""
#     img = cv2.imread(str(image_path))
#     if img is None:
#         raise ValueError(f"无法加载图片: {image_path}")
    
#     if target_size is not None:
#         img = cv2.resize(img, target_size)
    
#     return img

# def apply_colormap_to_gt(gt_path, palette, target_size=None):
#     """对GT应用调色板上色，背景（值为255或0）设为黑色"""
#     # 加载GT（应该是单通道的索引图像）
#     gt = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
#     if gt is None:
#         raise ValueError(f"无法加载GT: {gt_path}")
    
#     # NYU数据集的GT值范围是1-40（1是背景？），需要转换为0-39
#     # 根据您的代码，gt_transform会减1，所以这里也做同样的处理
#     gt = gt - 1
    
#     # 将背景（-1）设置为0，这样会在后面的索引中对应黑色
#     gt = np.where(gt == -1, 0, gt)
    
#     # 确保GT值在0-39范围内
#     gt = np.clip(gt, 0, len(palette) - 1)
    
#     # 直接使用palette进行索引上色（与plt.imshow(palette[label_img])相同效果）
#     colored_gt = palette[gt]
    
#     # 转换RGB到BGR（因为OpenCV使用BGR）
#     colored_gt = cv2.cvtColor(colored_gt, cv2.COLOR_RGB2BGR)
    
#     if target_size is not None:
#         colored_gt = cv2.resize(colored_gt, target_size)
    
#     return colored_gt

# def concatenate_horizontal(images, gap=5):
#     """水平拼接图片，带间隙"""
#     if not images:
#         return None
    
#     # 确保所有图片高度一致
#     heights = [img.shape[0] for img in images]
#     max_height = max(heights)
    
#     # 调整图片高度
#     resized_images = []
#     for img in images:
#         h, w = img.shape[:2]
#         if h != max_height:
#             scale = max_height / h
#             new_w = int(w * scale)
#             img = cv2.resize(img, (new_w, max_height))
#         resized_images.append(img)
    
#     # 计算总宽度
#     total_width = sum(img.shape[1] for img in resized_images) + gap * (len(images) - 1)
#     result = np.ones((max_height, total_width, 3), dtype=np.uint8) * 255
    
#     x_offset = 0
#     for img in resized_images:
#         h, w = img.shape[:2]
#         result[:h, x_offset:x_offset+w] = img
#         x_offset += w + gap
    
#     return result

# def concatenate_vertical(images, gap=10):
#     """垂直拼接图片，带间隙"""
#     if not images:
#         return None
    
#     # 确保所有图片宽度一致
#     widths = [img.shape[1] for img in images]
#     max_width = max(widths)
    
#     # 调整图片宽度
#     resized_images = []
#     for img in images:
#         h, w = img.shape[:2]
#         if w != max_width:
#             scale = max_width / w
#             new_h = int(h * scale)
#             img = cv2.resize(img, (max_width, new_h))
#         resized_images.append(img)
    
#     # 计算总高度（加上间隙）
#     total_height = sum(img.shape[0] for img in resized_images) + gap * (len(images) - 1)
#     result = np.ones((total_height, max_width, 3), dtype=np.uint8) * 255
    
#     y_offset = 0
#     for img in resized_images:
#         h, w = img.shape[:2]
#         result[y_offset:y_offset+h, :w] = img
#         y_offset += h + gap
    
#     return result

# def create_label_image(text, height, font_scale=0.8, font_thickness=2, padding=20):
#     """创建标签图像"""
#     # 测量文字大小
#     (text_width, text_height), baseline = cv2.getTextSize(
#         text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)
    
#     # 标签宽度 = 文字宽度 + 左右padding
#     label_width = text_width + padding * 2
#     # 标签图像
#     label_img = np.ones((height, label_width, 3), dtype=np.uint8) * 255
    
#     # 居中放置文字
#     text_x = (label_width - text_width) // 2
#     text_y = (height + text_height) // 2
    
#     cv2.putText(label_img, text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 
#                 font_scale, (0, 0, 0), font_thickness, cv2.LINE_AA)
    
#     return label_img

# def main():
#     # 设置文件夹路径
#     base_path = "."  # 修改为您的根目录
#     folders = {
#         'image': "/home/kaiwei/deeplearning/DFormer/DFormer-main/datasets/NYUDepthv2/RGB",
#         'gt': "/home/kaiwei/deeplearning/DFormer/DFormer-main/datasets/NYUDepthv2/Label",
#         'a': "/home/kaiwei/deeplearning/DFormer/DFormer-main/output_Dformerv2_large/NYUDepthv2/RGB",
#         'b': "/home/kaiwei/program/PDDM/pred",
#         'c': "/home/kaiwei/deeplearning/DFormer/DFormer-main/output_final_pd/NYUDepthv2/RGB"
#     }
    
#     # 加载调色板
#     palette_path = "./utils/nyucmap.npy"
#     if not os.path.exists(palette_path):
#         print(f"错误: 找不到调色板文件 {palette_path}")
#         return
#     else:
#         palette = np.load(palette_path)
#         print(f"成功加载调色板，形状: {palette.shape}")
#         print(f"调色板包含 {palette.shape[0]} 个颜色（应该是40个类别+背景）")
    
#     # 输出文件夹
#     output_folder = os.path.join(base_path, 'output_all_pred3')
#     os.makedirs(output_folder, exist_ok=True)
    
#     # 获取各个文件夹中排序后的文件列表
#     print("正在读取文件夹...")
#     a_files_sorted = get_sorted_files(folders['a'], 'a')
#     b_files_sorted = get_sorted_files(folders['b'], 'b')
#     c_files_sorted = get_sorted_files(folders['c'], 'c')
    
#     print(f"a文件夹中找到 {len(a_files_sorted)} 个文件")
#     print(f"b文件夹中找到 {len(b_files_sorted)} 个文件")
#     print(f"c文件夹中找到 {len(c_files_sorted)} 个文件")
    
#     # 确保数量一致
#     n = len(a_files_sorted)
#     if len(b_files_sorted) != n or len(c_files_sorted) != n:
#         print(f"警告: 文件数量不一致! a:{n}, b:{len(b_files_sorted)}, c:{len(c_files_sorted)}")
#         n = min(n, len(b_files_sorted), len(c_files_sorted))
#         print(f"将使用前 {n} 组数据")
    
#     # 收集所有需要拼接的组
#     groups = []
#     for idx in range(n):
#         a_path = a_files_sorted[idx]
#         b_path = b_files_sorted[idx]
#         c_path = c_files_sorted[idx]
        
#         # 从a文件名中提取实际的x编号
#         a_filename = a_path.name
#         match = re.search(r'(\d+)_pred\.png', a_filename)
#         if not match:
#             print(f"警告: 无法解析a文件名 {a_filename}")
#             continue
#         x = int(match.group(1))
        
#         # 查找对应的image和gt文件（使用x编号）
#         image_path = Path(folders['image']) / f"{x}.jpg"
#         gt_path = Path(folders['gt']) / f"{x}.png"
        
#         # 检查文件是否存在
#         if not image_path.exists():
#             print(f"警告: 找不到图片 {image_path}")
#             continue
#         if not gt_path.exists():
#             print(f"警告: 找不到GT {gt_path}")
#             continue
        
#         groups.append({
#             'x': x,
#             'position': idx,  # 排序位置（对应b中的y值）
#             'image': image_path,
#             'gt': gt_path,
#             'a': a_path,
#             'b': b_path,
#             'c': c_path
#         })
    
#     print(f"成功匹配 {len(groups)} 组图片")
    
#     if len(groups) == 0:
#         print("没有找到任何可用的图片组！")
#         return
    
#     # 确定统一的大小（使用第一组image作为参考）
#     first_img = cv2.imread(str(groups[0]['image']))
#     target_height = first_img.shape[0]
#     target_width = first_img.shape[1]
#     target_size = (target_width, target_height)
    
#     # 参数设置
#     horizontal_gap = 25      # 水平方向图片间隔（像素）
#     vertical_gap = 20       # 垂直方向行间隔（像素）
#     font_scale = 0.8
#     font_thickness = 2
#     label_padding = 20      # 标签左右边距
    
#     # 计算标签宽度（基于最长的x值）
#     max_x = max(group['x'] for group in groups)
#     sample_text = f"x={max_x}"
#     (text_width, text_height), baseline = cv2.getTextSize(
#         sample_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)
#     label_width = text_width + label_padding * 2
    
#     # 每10个一组进行垂直拼接
#     batch_size = 10
#     for batch_idx in range(0, len(groups), batch_size):
#         batch = groups[batch_idx:batch_idx+batch_size]
#         rows = []  # 存储每一行（已经带标签）
        
#         for group in batch:
#             # 加载图片
#             img_image = load_image(group['image'], target_size)
            
#             # 处理GT（上色）
#             img_gt = apply_colormap_to_gt(group['gt'], palette, target_size)
            
#             img_a = load_image(group['a'], target_size)
#             img_b = load_image(group['b'], target_size)
#             img_c = load_image(group['c'], target_size)
            
#             # 水平拼接5张图片
#             horizontal_concat = concatenate_horizontal(
#                 [img_image, img_gt, img_a, img_b, img_c], 
#                 gap=horizontal_gap
#             )
            
#             # 创建左侧标签（高度与horizontal_concat相同）
#             label_img = create_label_image(
#                 f"x={group['x']}", 
#                 horizontal_concat.shape[0],
#                 font_scale=font_scale,
#                 font_thickness=font_thickness,
#                 padding=label_padding
#             )
            
#             # 将标签和水平拼接图合并
#             row_with_label = np.hstack([label_img, horizontal_concat])
#             rows.append(row_with_label)
        
#         # 垂直拼接所有行（带间隙）
#         if rows:
#             vertical_result = concatenate_vertical(rows, gap=vertical_gap)
            
#             # 保存结果
#             output_path = os.path.join(output_folder, f'batch_{batch_idx//batch_size + 1:04d}.png')
#             cv2.imwrite(output_path, vertical_result)
#             print(f"已保存: {output_path} (包含 {len(batch)} 张图片)")
    
#     print("处理完成！")

# if __name__ == "__main__":
#     main()

import os
import cv2
import numpy as np
from pathlib import Path
import re

def natural_sort_key(s):
    """自然排序键函数"""
    return [int(c) if c.isdigit() else c.lower() for c in re.split('([0-9]+)', s)]

def get_number_from_filename(filename, pattern):
    """从文件名中提取数字"""
    if pattern == 'a' or pattern == 'c':
        # x_pred.png 格式
        match = re.search(r'(\d+)_pred\.png', filename)
    elif pattern == 'b':
        # mask_y.png 格式
        match = re.search(r'mask_(\d+)\.png', filename)
    elif pattern == 'image':
        # x.jpg 格式
        match = re.search(r'(\d+)\.jpg', filename)
    elif pattern == 'gt':
        # x.png 格式
        match = re.search(r'(\d+)\.png', filename)
    else:
        return None
    
    if match:
        return int(match.group(1))
    return None

def get_sorted_files(folder_path, pattern):
    """获取文件夹中的所有文件，并按数字排序后返回"""
    folder = Path(folder_path)
    if not folder.exists():
        raise ValueError(f"文件夹不存在: {folder_path}")
    
    files_with_nums = []
    for file_path in folder.iterdir():
        if file_path.is_file():
            num = get_number_from_filename(file_path.name, pattern)
            if num is not None:
                files_with_nums.append((num, file_path))
    
    # 按数字排序
    files_with_nums.sort(key=lambda x: x[0])
    return files_with_nums

def load_image(image_path, target_size=None):
    """加载RGB图片"""
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"无法加载图片: {image_path}")
    
    if target_size is not None:
        img = cv2.resize(img, target_size)
    
    return img

def apply_colormap_to_gt(gt_path, palette, target_size=None):
    """对GT应用调色板上色，背景（值为0）设为黑色"""
    gt = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
    if gt is None:
        raise ValueError(f"无法加载GT: {gt_path}")
    
    # NYU数据集的GT值范围是1-40，转换为0-39
    gt = gt - 1
    gt = np.where(gt == -1, 0, gt)
    gt = np.clip(gt, 0, len(palette) - 1)
    
    colored_gt = palette[gt]
    colored_gt = cv2.cvtColor(colored_gt, cv2.COLOR_RGB2BGR)
    
    if target_size is not None:
        colored_gt = cv2.resize(colored_gt, target_size)
    
    return colored_gt

def concatenate_horizontal(images, gap=20):
    """水平拼接图片，带间隙"""
    if not images:
        return None
    
    heights = [img.shape[0] for img in images]
    max_height = max(heights)
    
    resized_images = []
    for img in images:
        h, w = img.shape[:2]
        if h != max_height:
            scale = max_height / h
            new_w = int(w * scale)
            img = cv2.resize(img, (new_w, max_height))
        resized_images.append(img)
    
    total_width = sum(img.shape[1] for img in resized_images) + gap * (len(images) - 1)
    result = np.ones((max_height, total_width, 3), dtype=np.uint8) * 255
    
    x_offset = 0
    for img in resized_images:
        h, w = img.shape[:2]
        result[:h, x_offset:x_offset+w] = img
        x_offset += w + gap
    
    return result

def concatenate_vertical(images, gap=20):
    """垂直拼接图片，带间隙"""
    if not images:
        return None
    
    widths = [img.shape[1] for img in images]
    max_width = max(widths)
    
    resized_images = []
    for img in images:
        h, w = img.shape[:2]
        if w != max_width:
            scale = max_width / w
            new_h = int(h * scale)
            img = cv2.resize(img, (max_width, new_h))
        resized_images.append(img)
    
    total_height = sum(img.shape[0] for img in resized_images) + gap * (len(images) - 1)
    result = np.ones((total_height, max_width, 3), dtype=np.uint8) * 255
    
    y_offset = 0
    for img in resized_images:
        h, w = img.shape[:2]
        result[y_offset:y_offset+h, :w] = img
        y_offset += h + gap
    
    return result

def create_label_image(text, height, font_scale=0.8, font_thickness=2, padding=20):
    """创建标签图像"""
    (text_width, text_height), baseline = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)
    
    label_width = text_width + padding * 2
    label_img = np.ones((height, label_width, 3), dtype=np.uint8) * 255
    
    text_x = (label_width - text_width) // 2
    text_y = (height + text_height) // 2
    
    cv2.putText(label_img, text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 
                font_scale, (0, 0, 0), font_thickness, cv2.LINE_AA)
    
    return label_img

def main():
    # 设置文件夹路径
    base_path = "."  # 修改为您的根目录
    folders = {
        'image': "/home/kaiwei/deeplearning/DFormer/DFormer-main/datasets/NYUDepthv2/RGB",
        'gt': "/home/kaiwei/deeplearning/DFormer/DFormer-main/datasets/NYUDepthv2/Label",
        'a': "/home/kaiwei/deeplearning/DFormer/DFormer-main/output_Dformerv2_large/NYUDepthv2/RGB",
        'b': "/home/kaiwei/program/PDDM/pred",
        'c': "/home/kaiwei/deeplearning/DFormer/DFormer-main/output_final_pd/NYUDepthv2/RGB"
    }
    
    # 自定义要处理的序号列表
    custom_numbers = [32,36, 46,   131, 173, 187, 196, 309,350, 461,510]
    
    # 加载调色板
    palette_path = "./utils/nyucmap.npy"
    if not os.path.exists(palette_path):
        print(f"错误: 找不到调色板文件 {palette_path}")
        return
    else:
        palette = np.load(palette_path)
        print(f"成功加载调色板，形状: {palette.shape}")
    
    # 输出文件夹
    output_folder = os.path.join(base_path, 'output-cum')
    os.makedirs(output_folder, exist_ok=True)
    
    # 获取a文件夹中所有文件及其编号的映射
    print("正在读取a文件夹...")
    a_files_with_nums = get_sorted_files(folders['a'], 'a')
    a_file_map = {num: path for num, path in a_files_with_nums}
    print(f"a文件夹中找到 {len(a_files_with_nums)} 个文件")
    
    # 获取b和c文件夹中排序后的文件列表（用于对齐）
    print("正在读取b和c文件夹...")
    b_files_sorted = get_sorted_files(folders['b'], 'b')
    c_files_sorted = get_sorted_files(folders['c'], 'c')
    
    print(f"b文件夹中找到 {len(b_files_sorted)} 个文件")
    print(f"c文件夹中找到 {len(c_files_sorted)} 个文件")
    
    # 创建b和c的映射（按排序位置）
    b_file_by_position = {idx: path for idx, (_, path) in enumerate(b_files_sorted)}
    c_file_by_position = {idx: path for idx, (_, path) in enumerate(c_files_sorted)}
    
    # 收集需要拼接的组
    groups = []
    
    for target_x in custom_numbers:
        # 检查a文件夹中是否有这个文件
        if target_x not in a_file_map:
            print(f"警告: 序号 {target_x} 在a文件夹中不存在，跳过")
            continue
        
        a_path = a_file_map[target_x]
        
        # 找到这个a文件在排序列表中的位置（用于对齐b和c）
        a_positions = {num: idx for idx, (num, _) in enumerate(a_files_with_nums)}
        if target_x not in a_positions:
            print(f"警告: 无法找到序号 {target_x} 的排序位置，跳过")
            continue
        
        position = a_positions[target_x]
        
        # 检查b和c在该位置是否有文件
        if position not in b_file_by_position:
            print(f"警告: 位置 {position} 在b文件夹中不存在文件，跳过")
            continue
        if position not in c_file_by_position:
            print(f"警告: 位置 {position} 在c文件夹中不存在文件，跳过")
            continue
        
        b_path = b_file_by_position[position]
        c_path = c_file_by_position[position]
        
        # 查找对应的image和gt文件
        image_path = Path(folders['image']) / f"{target_x}.jpg"
        gt_path = Path(folders['gt']) / f"{target_x}.png"
        
        if not image_path.exists():
            print(f"警告: 找不到图片 {image_path}，跳过")
            continue
        if not gt_path.exists():
            print(f"警告: 找不到GT {gt_path}，跳过")
            continue
        
        groups.append({
            'x': target_x,
            'position': position,
            'image': image_path,
            'gt': gt_path,
            'a': a_path,
            'b': b_path,
            'c': c_path
        })
    
    print(f"成功匹配 {len(groups)} 组图片")
    
    if len(groups) == 0:
        print("没有找到任何可用的图片组！")
        return
    
    # 确定统一的大小
    first_img = cv2.imread(str(groups[0]['image']))
    target_height = first_img.shape[0]
    target_width = first_img.shape[1]
    target_size = (target_width, target_height)
    
    # 参数设置
    horizontal_gap = 25      # 水平方向图片间隔
    vertical_gap = 20        # 垂直方向行间隔
    font_scale = 0.8
    font_thickness = 2
    label_padding = 20
    
    # 计算标签宽度
    max_x = max(group['x'] for group in groups)
    sample_text = f"x={max_x}"
    (text_width, text_height), baseline = cv2.getTextSize(
        sample_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)
    label_width = text_width + label_padding * 2
    
    # 处理所有图片（不分组，全部在一张图上，因为只有12张）
    rows = []
    
    for group in groups:
        # 加载图片
        img_image = load_image(group['image'], target_size)
        img_gt = apply_colormap_to_gt(group['gt'], palette, target_size)
        img_a = load_image(group['a'], target_size)
        img_b = load_image(group['b'], target_size)
        img_c = load_image(group['c'], target_size)
        
        # 水平拼接5张图片
        horizontal_concat = concatenate_horizontal(
            [img_image, img_gt, img_a, img_b, img_c], 
            gap=horizontal_gap
        )
        
        # 创建左侧标签
        label_img = create_label_image(
            f"x={group['x']}", 
            horizontal_concat.shape[0],
            font_scale=font_scale,
            font_thickness=font_thickness,
            padding=label_padding
        )
        
        # 合并标签和图片
        # row_with_label = np.hstack([label_img, horizontal_concat])
        row_with_label = np.hstack([horizontal_concat])
        rows.append(row_with_label)
    
    # 垂直拼接所有行
    if rows:
        vertical_result = concatenate_vertical(rows, gap=vertical_gap)
        
        # 保存结果
        output_path = os.path.join(output_folder, f'custom_selection.png')
        cv2.imwrite(output_path, vertical_result)
        print(f"已保存: {output_path} (包含 {len(groups)} 张图片)")
    
    print("处理完成！")

if __name__ == "__main__":
    main()