# -*- coding: utf-8 -*-
"""
漫画人物提取与单独上色工具
Character Extraction & Colorization Tool for Comics

功能:
1. 自动检测漫画分镜 (Panels)
2. 从每个分镜中提取人物角色
3. 为每个提取的人物单独上色
4. 支持自定义颜色方案

作者: AI Cartoon Pro
"""

import os
import sys
import numpy as np
import cv2
from PIL import Image, ImageDraw
import json
import warnings
warnings.filterwarnings('ignore')


class PanelDetector:
    """漫画分镜检测器"""

    def __init__(self):
        pass

    def detect_panels(self, image):
        """
        检测漫画中的分镜区域
        
        Args:
            image: BGR 格式的图像
            
        Returns:
            panels: 分镜区域列表 [(x, y, w, h), ...]
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # 二值化
        _, binary = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY)
        
        # 找到黑色边框（分镜边界）
        black_mask = cv2.inRange(gray, 0, 50)
        
        # 膨胀连接断裂的边框
        kernel = np.ones((5, 5), np.uint8)
        dilated = cv2.dilate(black_mask, kernel, iterations=2)
        
        # 找到分镜内部的白色区域
        contours, hierarchy = cv2.findContours(
            255 - dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        
        h, w = image.shape[:2]
        panels = []
        
        for contour in contours:
            x, y, pw, ph = cv2.boundingRect(contour)
            area = pw * ph
            img_area = h * w
            
            # 过滤：太小的不是分镜，太大的（整个图片）也跳过
            if area > img_area * 0.05 and area < img_area * 0.95:
                aspect = pw / ph if ph > 0 else 0
                if 0.2 < aspect < 5.0:
                    # 添加一些内边距避免边框
                    padding = 3
                    x = max(0, x + padding)
                    y = max(0, y + padding)
                    pw = min(w - x, pw - padding * 2)
                    ph = min(h - y, ph - padding * 2)
                    
                    if pw > 20 and ph > 20:
                        panels.append((x, y, pw, ph))
        
        # 如果检测不到分镜，返回整个图像作为一个分镜
        if len(panels) == 0:
            panels = [(0, 0, w, h)]
        
        # 按位置排序（从上到下，从左到右）
        panels = sorted(panels, key=lambda p: (p[1] // (h // 4), p[0]))
        
        return panels


class CharacterExtractor:
    """漫画人物提取器"""

    def __init__(self, min_area_ratio=0.02):
        """
        Args:
            min_area_ratio: 最小人物面积占比（相对于分镜面积）
        """
        self.min_area_ratio = min_area_ratio

    def extract_characters_opencv(self, panel_image, panel_mask=None):
        """
        使用 OpenCV 从分镜中提取人物
        
        Args:
            panel_image: 分镜图像 (BGR)
            panel_mask: 可选的遮罩
            
        Returns:
            characters: 提取的人物列表，每项包含:
                - bbox: (x, y, w, h)
                - mask: 人物遮罩
                - image: 裁出的人物图像（带透明背景）
        """
        h, w = panel_image.shape[:2]
        gray = cv2.cvtColor(panel_image, cv2.COLOR_BGR2GRAY)
        
        characters = []
        
        # 方法1: 基于边缘检测和轮廓分析
        edges = cv2.Canny(gray, 50, 150)
        
        # 膨胀边缘来连接相邻线条
        kernel_h = np.ones((1, 15), np.uint8)
        kernel_v = np.ones((15, 1), np.uint8)
        dilated_h = cv2.dilate(edges, kernel_h, iterations=1)
        dilated_v = cv2.dilate(edges, kernel_v, iterations=1)
        dilated = cv2.bitwise_or(dilated_h, dilated_v)
        
        # 找到外部轮廓（人物的外轮廓）
        contours, hierarchy = cv2.findContours(
            dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        
        panel_area = h * w
        min_area = panel_area * self.min_area_ratio
        
        for contour in contours:
            area = cv2.contourArea(contour)
            
            if area < min_area:
                continue
            
            x, y, cw, ch = cv2.boundingRect(contour)
            
            # 创建人物遮罩
            char_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.drawContours(char_mask, [contour], -1, 255, -1)
            
            # 填充孔洞
            char_mask = cv2.morphologyEx(
                char_mask, cv2.MORPH_CLOSE, 
                np.ones((30, 30), np.uint8), iterations=2
            )
            
            # 扩展遮罩区域，确保覆盖完整的人物
            char_mask = cv2.dilate(char_mask, np.ones((5, 5), np.uint8), iterations=1)
            
            # 裁剪出人物
            char_image = self._crop_character(panel_image, char_mask, x, y, cw, ch)
            
            if char_image is not None and char_image.shape[0] > 20 and char_image.shape[1] > 20:
                characters.append({
                    'bbox': (x, y, cw, ch),
                    'mask': char_mask[y:y+ch, x:x+cw],
                    'image': char_image,
                    'area': area
                })
        
        # 如果 OpenCV 方法检测不到人物，尝试基于连通域的方法
        if len(characters) == 0:
            characters = self._extract_connected_components(panel_image)
        
        return characters

    def _extract_connected_components(self, panel_image):
        """基于连通域的备用提取方法"""
        h, w = panel_image.shape[:2]
        gray = cv2.cvtColor(panel_image, cv2.COLOR_BGR2GRAY)
        
        # 找到非白色的区域（包含人物的区域）
        _, binary = cv2.threshold(gray, 230, 255, cv2.THRESH_BINARY_INV)
        
        # 连通域分析
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            binary, connectivity=8
        )
        
        panel_area = h * w
        min_area = panel_area * self.min_area_ratio * 0.5
        characters = []
        
        for i in range(1, num_labels):  # 跳过背景（标签0）
            area = stats[i, cv2.CC_STAT_AREA]
            
            if area < min_area:
                continue
            
            x = stats[i, cv2.CC_STAT_LEFT]
            y = stats[i, cv2.CC_STAT_TOP]
            cw = stats[i, cv2.CC_STAT_WIDTH]
            ch = stats[i, cv2.CC_STAT_HEIGHT]
            
            # 创建遮罩
            mask = np.zeros((h, w), dtype=np.uint8)
            mask[labels == i] = 255
            
            # 填充遮罩
            kernel = np.ones((15, 15), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
            
            # 裁剪人物
            char_image = self._crop_character(panel_image, mask, x, y, cw, ch)
            
            if char_image is not None:
                characters.append({
                    'bbox': (x, y, cw, ch),
                    'mask': mask[y:y+ch, x:x+cw],
                    'image': char_image,
                    'area': area
                })
        
        return characters

    def _crop_character(self, panel_image, full_mask, x, y, w, h):
        """裁剪出单个人物区域"""
        # 扩展边界框以覆盖更多人物区域
        pad = 10
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(panel_image.shape[1], x + w + pad)
        y2 = min(panel_image.shape[0], y + h + pad)
        
        # 创建带透明通道的图像
        cropped_img = panel_image[y1:y2, x1:x2].copy()
        mask_cropped = full_mask[y1:y2, x1:x2]
        
        # 转换为 RGBA
        if cropped_img.shape[2] == 3:
            rgba = np.zeros((cropped_img.shape[0], cropped_img.shape[1], 4), dtype=np.uint8)
            rgba[:, :, :3] = cropped_img
            rgba[:, :, 3] = mask_cropped  # Alpha 通道
            return rgba
        
        return None


class CharacterColorizer:
    """人物上色器"""

    # 预设颜色方案 (BGR 格式)
    COLOR_PRESETS = {
        'warm': {
            'skin': (120, 180, 230),      # 暖色皮肤
            'hair': (60, 80, 120),        # 棕色头发
            'clothes': (50, 100, 200),    # 红色衣服
            'background': (200, 220, 240),# 温暖背景
        },
        'cool': {
            'skin': (140, 190, 200),      # 冷色皮肤
            'hair': (80, 80, 100),        # 深色头发
            'clothes': (180, 120, 50),    # 蓝色衣服
            'background': (240, 230, 210),# 冷色背景
        },
        'natural': {
            'skin': (130, 195, 240),      # 自然肤色
            'hair': (50, 50, 50),         # 黑发
            'clothes': (80, 160, 80),     # 绿色衣服
            'background': (230, 230, 230),# 中性背景
        },
        'vivid': {
            'skin': (120, 180, 240),      # 亮色皮肤
            'hair': (30, 50, 200),        # 鲜艳红发
            'clothes': (255, 0, 255),     # 紫色衣服
            'background': (100, 200, 255),# 天空蓝
        },
        'pastel': {
            'skin': (170, 210, 240),      # 粉嫩皮肤
            'hair': (150, 150, 200),      # 淡紫发
            'clothes': (200, 200, 240),   # 柔和衣服
            'background': (230, 240, 250),# 柔和背景
        },
    }

    def __init__(self, color_scheme='natural'):
        """
        Args:
            color_scheme: 颜色方案名称
        """
        self.set_color_scheme(color_scheme)

    def set_color_scheme(self, scheme_name):
        """设置颜色方案"""
        if scheme_name in self.COLOR_PRESETS:
            self.colors = self.COLOR_PRESETS[scheme_name].copy()
            self.scheme_name = scheme_name
        else:
            self.colors = self.COLOR_PRESETS['natural'].copy()
            self.scheme_name = 'natural'

    def set_custom_color(self, part, bgr_color):
        """设置自定义颜色"""
        self.colors[part] = bgr_color

    def colorize_character(self, character_rgba, style='smooth'):
        """
        对单个人物进行上色
        
        Args:
            character_rgba: RGBA 格式的人物图像
            style: 上色风格 ('smooth'平滑, 'bold'粗线条, 'gradient'渐变)
            
        Returns:
            colored: 上色后的人物图像 (RGBA)
        """
        if character_rgba is None or character_rgba.shape[0] == 0:
            return None

        h, w = character_rgba.shape[:2]
        rgb = character_rgba[:, :, :3].copy()
        alpha = character_rgba[:, :, 3]
        
        gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
        
        # 创建结果图像
        colored = np.zeros_like(rgb)
        
        if style == 'smooth':
            colored = self._colorize_smooth(gray, rgb, alpha)
        elif style == 'bold':
            colored = self._colorize_bold(gray, rgb, alpha)
        elif style == 'gradient':
            colored = self._colorize_gradient(gray, rgb, alpha)
        else:
            colored = self._colorize_smooth(gray, rgb, alpha)
        
        # 保持原始黑色线条不变
        lines = cv2.inRange(gray, 0, 60)
        colored[lines > 0] = rgb[lines > 0]
        
        # 恢复透明度通道
        result = np.zeros((h, w, 4), dtype=np.uint8)
        result[:, :, :3] = colored
        result[:, :, 3] = alpha
        
        return result

    def _colorize_smooth(self, gray, original, alpha):
        """平滑上色"""
        h, w = gray.shape
        
        # 创建基础颜色层
        colored = np.zeros((h, w, 3), dtype=np.float32)
        
        # 使用分割来区分人物部位
        # 皮肤区域（较亮的非线条区域）
        skin_mask = cv2.inRange(gray, 150, 230) & (alpha > 0)
        # 衣服区域（中等亮度）
        clothes_mask = cv2.inRange(gray, 100, 180) & (alpha > 0)
        # 头发区域（较暗的非线条区域）
        hair_mask = cv2.inRange(gray, 60, 130) & (alpha > 0)
        
        # 应用颜色
        for i in range(3):
            colored[:, :, i] = gray.astype(np.float32)
        
        # 皮肤着色
        skin_color = np.array(self.colors['skin'], dtype=np.float32)
        for i in range(3):
            colored[:, :, i] = np.where(
                skin_mask > 0,
                skin_color[i] * 0.3 + gray * 0.7,
                colored[:, :, i]
            )
        
        # 衣服着色
        clothes_color = np.array(self.colors['clothes'], dtype=np.float32)
        for i in range(3):
            colored[:, :, i] = np.where(
                clothes_mask > 0,
                clothes_color[i] * 0.35 + gray * 0.65,
                colored[:, :, i]
            )
        
        # 头发着色
        hair_color = np.array(self.colors['hair'], dtype=np.float32)
        for i in range(3):
            colored[:, :, i] = np.where(
                hair_mask > 0,
                hair_color[i] * 0.4 + gray * 0.6,
                colored[:, :, i]
            )
        
        # 平滑过渡
        colored = cv2.GaussianBlur(colored, (5, 5), 0)
        
        return np.clip(colored, 0, 255).astype(np.uint8)

    def _colorize_bold(self, gray, original, alpha):
        """粗线条风格上色 - 更大胆的色彩"""
        h, w = gray.shape
        colored = np.zeros((h, w, 3), dtype=np.float32)
        
        # 应用更强的颜色混合
        skin_mask = cv2.inRange(gray, 140, 230) & (alpha > 0)
        clothes_mask = cv2.inRange(gray, 90, 170) & (alpha > 0)
        hair_mask = cv2.inRange(gray, 50, 120) & (alpha > 0)
        
        for i in range(3):
            colored[:, :, i] = gray.astype(np.float32)
        
        # 更强的颜色混合
        skin_color = np.array(self.colors['skin'], dtype=np.float32)
        clothes_color = np.array(self.colors['clothes'], dtype=np.float32)
        hair_color = np.array(self.colors['hair'], dtype=np.float32)
        
        for i in range(3):
            colored[:, :, i] = np.where(
                skin_mask > 0,
                skin_color[i] * 0.5 + gray * 0.5,
                colored[:, :, i]
            )
            colored[:, :, i] = np.where(
                clothes_mask > 0,
                clothes_color[i] * 0.6 + gray * 0.4,
                colored[:, :, i]
            )
            colored[:, :, i] = np.where(
                hair_mask > 0,
                hair_color[i] * 0.55 + gray * 0.45,
                colored[:, :, i]
            )
        
        return np.clip(colored, 0, 255).astype(np.uint8)

    def _colorize_gradient(self, gray, original, alpha):
        """渐变色上色"""
        h, w = gray.shape
        colored = np.zeros((h, w, 3), dtype=np.float32)
        
        # 创建水平渐变
        gradient = np.linspace(0, 1, w)
        gradient = np.tile(gradient, (h, 1))
        
        skin_color = np.array(self.colors['skin'], dtype=np.float32)
        clothes_color = np.array(self.colors['clothes'], dtype=np.float32)
        
        for i in range(3):
            colored[:, :, i] = gray.astype(np.float32)
            colored[:, :, i] = np.where(
                alpha > 0,
                gray * (1 - gradient * 0.3) + clothes_color[i] * gradient * 0.3,
                gray
            )
        
        return np.clip(colored, 0, 255).astype(np.uint8)


class ComicProcessor:
    """漫画处理器 - 整合所有功能"""

    def __init__(self, output_dir='output'):
        self.panel_detector = PanelDetector()
        self.char_extractor = CharacterExtractor()
        self.colorizer = CharacterColorizer()
        self.output_dir = output_dir
        self._setup_output_dirs()

    def _setup_output_dirs(self):
        """创建输出目录"""
        dirs = [
            self.output_dir,
            os.path.join(self.output_dir, 'panels'),
            os.path.join(self.output_dir, 'characters'),
            os.path.join(self.output_dir, 'colored'),
            os.path.join(self.output_dir, 'results'),
        ]
        for d in dirs:
            os.makedirs(d, exist_ok=True)

    def process_image(self, image_path, color_scheme='natural', color_style='smooth',
                      extract_characters=True, save_intermediate=True):
        """
        处理单张漫画图片
        
        Args:
            image_path: 图片路径
            color_scheme: 颜色方案
            color_style: 上色风格
            extract_characters: 是否提取人物
            save_intermediate: 是否保存中间结果
            
        Returns:
            result: 处理结果字典
        """
        print(f"\n{'='*60}")
        print(f"处理: {os.path.basename(image_path)}")
        print(f"{'='*60}")
        
        # 读取图像
        image = cv2.imread(image_path)
        if image is None:
            print(f"错误: 无法读取图片 {image_path}")
            return None
        
        h, w = image.shape[:2]
        file_name = os.path.splitext(os.path.basename(image_path))[0]
        
        print(f"图像尺寸: {w}x{h}")
        
        # 1. 检测分镜
        print("\n[1/4] 检测分镜...")
        panels = self.panel_detector.detect_panels(image)
        print(f"  找到 {len(panels)} 个分镜")
        
        if save_intermediate:
            panel_vis = image.copy()
            for i, (px, py, pw, ph) in enumerate(panels):
                cv2.rectangle(panel_vis, (px, py), (px+pw, py+ph), (0, 255, 0), 3)
                cv2.putText(panel_vis, str(i+1), (px+10, py+30),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cv2.imwrite(
                os.path.join(self.output_dir, 'results', f'{file_name}_panels.jpg'),
                panel_vis
            )
        
        # 2. 提取人物
        all_characters = []
        
        if extract_characters:
            print("\n[2/4] 提取人物角色...")
            self.colorizer.set_color_scheme(color_scheme)
            
            for p_idx, (px, py, pw, ph) in enumerate(panels):
                panel_img = image[py:py+ph, px:px+pw]
                characters = self.char_extractor.extract_characters_opencv(panel_img)
                
                for c_idx, char in enumerate(characters):
                    all_characters.append({
                        'panel_idx': p_idx,
                        'char_idx': c_idx,
                        'global_idx': len(all_characters),
                        'data': char,
                        'panel_offset': (px, py)
                    })
            
            print(f"  共提取 {len(all_characters)} 个人物")
        
        # 3. 上色
        colored_results = []
        
        if extract_characters and len(all_characters) > 0:
            print(f"\n[3/4] 应用颜色方案 '{color_scheme}' ({color_style})...")
            
            for char_info in all_characters:
                char_rgba = char_info['data']['image']
                
                if char_rgba is not None:
                    colored = self.colorizer.colorize_character(char_rgba, style=color_style)
                    if colored is not None:
                        colored_results.append({
                            'char_info': char_info,
                            'colored': colored
                        })
        
        # 4. 合成最终结果
        print("\n[4/4] 合成结果...")
        final_image = image.copy()
        
        if colored_results:
            for result in colored_results:
                char_info = result['char_info']
                colored = result['colored']
                ox, oy = char_info['panel_offset']
                cx, cy, cw, ch = char_info['data']['bbox']
                
                # 调整到分镜坐标
                target_x = ox + cx
                target_y = oy + cy
                
                # 放置上色后的人物
                self._overlay_character(final_image, colored, target_x, target_y)
        
        # 保存最终结果
        output_path = os.path.join(
            self.output_dir, 'results', 
            f'{file_name}_colored_{color_scheme}.jpg'
        )
        cv2.imwrite(output_path, final_image)
        print(f"  已保存: {output_path}")
        
        # 保存单独的人物
        if save_intermediate and len(all_characters) > 0:
            print("\n  保存独立人物图像...")
            for char_info in all_characters:
                char_rgba = char_info['data']['image']
                if char_rgba is not None:
                    idx = char_info['global_idx']
                    rgba_img = Image.fromarray(
                        cv2.cvtColor(char_rgba, cv2.COLOR_BGRA2RGBA)
                    )
                    rgba_img.save(
                        os.path.join(self.output_dir, 'characters', f'{file_name}_char_{idx}.png')
                    )
            
            for result in colored_results:
                idx = result['char_info']['global_idx']
                colored_rgb = cv2.cvtColor(result['colored'], cv2.COLOR_BGRA2RGBA)
                rgba_img = Image.fromarray(colored_rgb)
                rgba_img.save(
                    os.path.join(self.output_dir, 'colored', f'{file_name}_char_{idx}_colored.png')
                )
        
        print(f"\n处理完成! 提取 {len(all_characters)} 个人物")
        
        return {
            'file_name': file_name,
            'panels': len(panels),
            'characters': len(all_characters),
            'colored_characters': len(colored_results),
            'output_path': output_path,
            'color_scheme': color_scheme
        }

    def _overlay_character(self, background, character_rgba, x, y):
        """将上色后的人物放置到背景上"""
        h, w = character_rgba.shape[:2]
        
        # 确保不超出边界
        if y + h > background.shape[0] or x + w > background.shape[1]:
            return
        if x < 0 or y < 0:
            return
        
        # 提取 alpha 通道
        alpha = character_rgba[:, :, 3:4].astype(np.float32) / 255.0
        fg = character_rgba[:, :, :3].astype(np.float32)
        bg = background[y:y+h, x:x+w].astype(np.float32)
        
        # alpha 混合
        blended = (fg * alpha + bg * (1 - alpha)).astype(np.uint8)
        background[y:y+h, x:x+w] = blended

    def batch_process(self, input_dir, color_scheme='natural', color_style='smooth',
                      extract_characters=True, file_extensions=None):
        """
        批量处理目录中的图片
        
        Args:
            input_dir: 输入目录
            color_scheme: 颜色方案
            color_style: 上色风格
            extract_characters: 是否提取人物
            file_extensions: 处理的文件扩展名列表
        """
        if file_extensions is None:
            file_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        
        results = []
        
        for filename in sorted(os.listdir(input_dir)):
            ext = os.path.splitext(filename)[1].lower()
            if ext in file_extensions:
                img_path = os.path.join(input_dir, filename)
                result = self.process_image(
                    img_path,
                    color_scheme=color_scheme,
                    color_style=color_style,
                    extract_characters=extract_characters
                )
                if result:
                    results.append(result)
        
        # 输出汇总
        print(f"\n{'='*60}")
        print(f"批量处理完成! 共处理 {len(results)} 张图片")
        print(f"{'='*60}")
        
        total_chars = sum(r['characters'] for r in results)
        total_colored = sum(r['colored_characters'] for r in results)
        print(f"  提取人物总数: {total_chars}")
        print(f"  成功上色: {total_colored}")
        
        return results


def main():
    """主函数 - 演示用法"""
    import argparse
    
    parser = argparse.ArgumentParser(description='漫画人物提取与上色工具')
    parser.add_argument('-i', '--input', type=str, default='images/test',
                       help='输入图片或目录路径')
    parser.add_argument('-o', '--output', type=str, default='output',
                       help='输出目录')
    parser.add_argument('-s', '--scheme', type=str, default='natural',
                       choices=['warm', 'cool', 'natural', 'vivid', 'pastel'],
                       help='颜色方案')
    parser.add_argument('--style', type=str, default='smooth',
                       choices=['smooth', 'bold', 'gradient'],
                       help='上色风格')
    parser.add_argument('--no-extract', action='store_true',
                       help='不提取人物（仅检测分镜）')
    
    args = parser.parse_args()
    
    # 切换到脚本所在目录
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if os.getcwd() != script_dir:
        os.chdir(script_dir)
    
    print("漫画人物提取与上色工具")
    print("=" * 60)
    print(f"颜色方案: {args.scheme}")
    print(f"上色风格: {args.style}")
    print(f"输入路径: {args.input}")
    print(f"输出目录: {args.output}")
    
    processor = ComicProcessor(output_dir=args.output)
    
    if os.path.isdir(args.input):
        # 批量处理
        processor.batch_process(
            args.input,
            color_scheme=args.scheme,
            color_style=args.style,
            extract_characters=not args.no_extract
        )
    elif os.path.isfile(args.input):
        # 单张处理
        processor.process_image(
            args.input,
            color_scheme=args.scheme,
            color_style=args.style,
            extract_characters=not args.no_extract
        )
    else:
        print(f"错误: 路径不存在 {args.input}")


if __name__ == '__main__':
    main()
