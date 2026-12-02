# -*- coding: utf-8 -*-
"""
AI Cartoon Pro — 漫画人物精准提取 + 单独上色
================================================
管线：
  Step 1  分镜检测        (OpenCV 轮廓法，复用 Cartoon maskrcnn 思路)
  Step 2  前景精准分割    (rembg / U2-Net，替代 Mask R-CNN)
  Step 3  人物分离        (连通域分析，一图多人拆成独立角色)
  Step 4  人物筛选        (过滤台词气泡、树木、分镜边框等)
  Step 5  单独保存        (每人一张透明 PNG)
  Step 6  单独上色        (MangaColorizator GAN)
  Step 7  合成回原图      (只给人物上色，其余保持黑白)

依赖：
  rembg      — U2-Net 精准抠图
  torchvision — MangaColorizator 上色
  cv2 / PIL  — 图像处理
"""

import os
import sys
import argparse
import warnings
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import numpy as np
import cv2
from PIL import Image

warnings.filterwarnings("ignore")

ROOT_DIR = Path(__file__).resolve().parent


# ============================================================
#  工具函数
# ============================================================
def pil_to_cv(img_pil: Image.Image) -> np.ndarray:
    arr = np.array(img_pil.convert("RGB"))
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def cv_to_pil(img_bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))


def cv_to_cvrgba(img_bgr: np.ndarray, mask_u8: np.ndarray) -> np.ndarray:
    """BGR + mask(0/255) → BGRA"""
    h, w = img_bgr.shape[:2]
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[:, :, :3] = img_bgr
    rgba[:, :, 3] = mask_u8
    return rgba


# ============================================================
#  Step 1  分镜检测
# ============================================================
class PanelDetector:
    """漫画分镜检测（黑色边框包围的白色区域）"""

    def detect(self, image_bgr: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        多层分镜检测：
          1. 黑色边框 → 白色区域轮廓（最外层）
          2. 对每个较大的白色矩形，再向内找一层子分镜
          3. 剔除几乎与父分镜等大的分镜（冗余）
        """
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        black_mask = cv2.inRange(gray, 0, 45)
        # 较温和的膨胀，避免相邻分镜被糊在一起
        dilated = cv2.dilate(black_mask, np.ones((3, 3), np.uint8), iterations=1)

        # 用 RETR_TREE 拿完整层次
        contours, hierarchy = cv2.findContours(
            255 - dilated, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
        )
        if hierarchy is None:
            return [(0, 0, w, h)]

        img_area = h * w
        raw_panels = []   # (x, y, pw, ph, area, has_child)

        # hierarchy: [Next, Prev, FirstChild, Parent]
        for i, c in enumerate(contours):
            hier = hierarchy[0, i]
            x, y, pw, ph = cv2.boundingRect(c)
            area = pw * ph
            if area < 400:                 # 太小跳过
                continue
            if area > img_area * 0.98:     # 几乎整页（由图像边缘产生）跳过
                continue
            aspect = pw / max(ph, 1)
            if not (0.15 < aspect < 6.0):
                continue
            has_child = hier[2] != -1      # 有没有子轮廓
            raw_panels.append((x, y, pw, ph, area, has_child))

        if not raw_panels:
            return [(0, 0, w, h)]

        # 关键筛选：
        #   如果一个大面板有子面板（has_child=True），只保留子面板；
        #   这样外框就被过滤掉了。
        # 先找所有没有子节点的叶子面板
        leaf = [p for p in raw_panels if not p[5]]
        inner = [p for p in raw_panels if p[5]]

        def contained_by(a, b):
            """a 是否被 b 包裹"""
            ax, ay, aw, ah = a[0], a[1], a[2], a[3]
            bx, by, bw, bh = b[0], b[1], b[2], b[3]
            return (bx <= ax <= bx + bw) and (by <= ay <= by + bh) and \
                   (bx <= ax + aw <= bx + bw) and (by <= ay + ah <= by + bh)

        # 从 inner 中剔除那些“自己就是某个 leaf 的父节点且面积差不多”的
        # 也就是：inner 被某个 leaf 覆盖 → 去掉 inner
        leaf_bboxes = [(p[0], p[1], p[2], p[3]) for p in leaf]
        filtered_inner = []
        for p in inner:
            x, y, pw, ph = p[0], p[1], p[2], p[3]
            redundant = False
            for lx, ly, lw, lh in leaf_bboxes:
                # leaf 几乎等于 inner 的内部区域（说明 inner 是 leaf 的外框）
                if (abs(lx - x) < 15 and abs(ly - y) < 15 and
                    abs((lw) - (pw - 30)) < 40 and abs((lh) - (ph - 30)) < 40):
                    redundant = True
                    break
            if not redundant:
                filtered_inner.append(p)

        candidates = leaf + filtered_inner
        if not candidates:
            candidates = raw_panels

        # 最终按面积比例 + 尺寸筛选
        panels = []
        for p in candidates:
            x, y, pw, ph = p[0], p[1], p[2], p[3]
            area_ratio = p[4] / img_area
            if area_ratio < 0.02:
                continue
            pad = 4
            x = max(0, x + pad); y = max(0, y + pad)
            pw = min(w - x, pw - pad * 2); ph = min(h - y, ph - pad * 2)
            if pw < 30 or ph < 30:
                continue
            panels.append((x, y, pw, ph))

        if not panels:
            panels = [(0, 0, w, h)]

        # 去掉彼此几乎重合的（保留较小的那个，通常是真正的分镜）
        deduped = []
        for x, y, pw, ph in sorted(panels, key=lambda p: p[2] * p[3]):
            ok = True
            for ex, ey, ew, eh in deduped:
                # 中心差不多就认为重合
                cx, cy = x + pw / 2, y + ph / 2
                ecx, ecy = ex + ew / 2, ey + eh / 2
                if abs(cx - ecx) < min(pw, ew) * 0.5 and abs(cy - ecy) < min(ph, eh) * 0.5:
                    ok = False; break
            if ok:
                deduped.append((x, y, pw, ph))
        panels = deduped

        # 排序
        row_h = h // max(len(panels), 1) // 2
        panels.sort(key=lambda p: (p[1] // max(row_h, 1), p[0]))
        return panels


# ============================================================
#  Step 2/3/4/4.5  精准分割 → 人物分离 → 过滤 → 补全
# ============================================================
class CharacterExtractor:
    """
    四重策略保证人物完整性：
      1. 双模型 rembg 融合 (u2net + isnet-general-use 取并集)
      2. 形态学闭运算 + 填充 mask 内部孔洞
      3. 边缘检测：mask 是否贴到 bbox 边缘 → 触发扩展补全
      4. GAN 二次抠图：分镜先上色 → 上色后重新 rembg → 取更完整的 mask
    """

    def __init__(self, primary_model="isnet-general-use",
                 secondary_model="u2net", min_area_ratio=0.008,
                 do_gan_refine=True):
        from rembg import new_session
        print(f"[Extractor] 加载 rembg: {primary_model} + {secondary_model}")
        self.sess_primary = new_session(primary_model)
        self.sess_secondary = new_session(secondary_model)
        self.min_area_ratio = min_area_ratio
        self.do_gan_refine = do_gan_refine

    # ─── 单次 rembg ───
    @staticmethod
    def _run_rembg(session, pil_img):
        from rembg import remove
        rgba = remove(
            pil_img, session=session,
            alpha_matting=True,
            alpha_matting_foreground_threshold=240,
            alpha_matting_background_threshold=10,
            post_process_mask=True,
        )
        alpha = np.array(rgba)[:, :, 0 if rgba.mode == "L" else 3]
        return (alpha > 128).astype(np.uint8) * 255

    # ─── 双模型融合 ───
    def _fused_mask(self, pil_img):
        """两次 rembg 取并集：isnet 更完整，u2net 边界更准"""
        m1 = self._run_rembg(self.sess_primary, pil_img)
        m2 = self._run_rembg(self.sess_secondary, pil_img)
        union = cv2.bitwise_or(m1, m2)
        # 轻微膨胀把断口连起来
        union = cv2.dilate(union, np.ones((2, 2), np.uint8), iterations=1)
        return union

    # ─── 形态学补洞 ───
    @staticmethod
    def _fill_holes(mask):
        """填充 mask 内部的小空洞（比如衣服上的白点、头发间隙）"""
        # 用 floodFill 从边缘开始填：没被填到的就是内部洞
        h, w = mask.shape
        filled = mask.copy()
        flood_mask = np.zeros((h + 2, w + 2), np.uint8)
        cv2.floodFill(filled, flood_mask, (0, 0), 255)
        flood_mask = flood_mask[1:-1, 1:-1]
        filled[flood_mask == 0] = 255  # 边缘区域的反 = 被洪水淹没 = 洞
        return filled

    @staticmethod
    def _closing(mask, kernel_size=11):
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    # ─── 边缘贴靠检测 ───
    @staticmethod
    def _touching_edge(mask, bbox):
        """mask 的前景像素是否贴到了 bbox 的某条边 → 被分镜裁掉了"""
        x, y, w, h = bbox
        # 扩成 bbox 范围内的 mask
        sub = mask[y:y + h, x:x + w]
        if sub.size == 0:
            return True
        edge_thin = 3
        top = (sub[:edge_thin, :] > 0).any()
        bot = (sub[-edge_thin:, :] > 0).any()
        left = (sub[:, :edge_thin] > 0).any()
        right = (sub[:, -edge_thin:] > 0).any()
        return any([top, bot, left, right])

    # ─── GAN 二次抠图 ───
    def _gan_refine(self, panel_bgr, panel_offset, existing_masks):
        """
        把分镜先上色 → 从上色结果里 rembg 再抠一遍 →
        用更完整的 mask 更新。上色后人物/背景颜色差异更明显。
        """
        from colorizator import MangaColorizator
        gen_path = ROOT_DIR / 'networks' / 'generator.zip'
        ext_path = ROOT_DIR / 'networks' / 'extractor.pth'
        colorizer = MangaColorizator('cpu', str(gen_path), str(ext_path))
        rgb = cv2.cvtColor(panel_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        colorizer.set_image(rgb, size=320, apply_denoise=False)
        out_rgb = colorizer.colorize()
        colored_bgr = cv2.cvtColor(
            (out_rgb * 255).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR
        )
        if colored_bgr.shape[:2] != panel_bgr.shape[:2]:
            colored_bgr = cv2.resize(colored_bgr, (panel_bgr.shape[1], panel_bgr.shape[0]))
        pil_colored = cv_to_pil(colored_bgr)
        fg_from_colored = self._fused_mask(pil_colored)
        return fg_from_colored

    # ─── 主入口 ───
    def extract_from_panels(
        self,
        image_bgr: np.ndarray,
        panels: List[Tuple[int, int, int, int]],
    ) -> List[Dict]:
        H, W = image_bgr.shape[:2]
        img_area = H * W

        filtered_panels = [
            p for p in panels
            if (p[2] * p[3]) >= img_area * 0.01
        ]

        all_characters = []

        for p_idx, (px, py, pw, ph) in enumerate(filtered_panels):
            panel_bgr = image_bgr[py:py + ph, px:px + pw]
            panel_area = pw * ph

            # ── Step 1: 双模型融合 rembg ──
            fg_mask = self._fused_mask(cv_to_pil(panel_bgr))
            if fg_mask.sum() == 0:
                continue

            # ── Step 2: 形态学补洞 ──
            fg_mask = self._closing(fg_mask, kernel_size=9)
            fg_mask = self._fill_holes(fg_mask)

            # ── 连通域拆分 ──
            num, labels, stats, _ = cv2.connectedComponentsWithStats(fg_mask, connectivity=8)
            min_area = panel_area * self.min_area_ratio

            panel_chars = []
            for i in range(1, num):
                x, y, w, h, area = stats[i]
                if area < min_area:
                    continue
                aspect = w / max(h, 1)
                area_ratio_panel = area / panel_area

                # (a) 极细长条（分镜边框）
                if aspect > 12 or aspect < 0.08:
                    continue

                comp_mask = (labels == i).astype(np.uint8) * 255

                # (b) 台词气泡：近圆形 + 有洞 + 面积不大
                if area_ratio_panel < 0.12 and 0.6 < aspect < 2.2:
                    contours_c, hierarchy_c = cv2.findContours(
                        comp_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
                    )
                    if hierarchy_c is not None:
                        num_holes = sum(1 for hh in hierarchy_c[0] if hh[2] != -1)
                        if num_holes >= 2:
                            continue

                if area < 400:
                    continue

                panel_chars.append({
                    'bbox_local': (x, y, w, h),
                    'area': area,
                    'aspect': aspect,
                    'mask_local': comp_mask,
                })

            # ── Step 3: 检测是否需要 GAN 补全 ──
            # 任何人物 mask 贴到分镜边缘，或整体前景占比太小 → 触发 GAN 细化
            need_gan = False
            if self.do_gan_refine:
                total_fg_ratio = cv2.countNonZero(fg_mask) / panel_area
                if total_fg_ratio < 0.30:   # 30% 以下说明漏了不少
                    need_gan = True
                else:
                    for pc in panel_chars:
                        if self._touching_edge(fg_mask, pc['bbox_local']):
                            need_gan = True
                            break

            if need_gan:
                print(f"    [补全] 分镜 {p_idx}: 触发 GAN 二次抠图")
                fg_refined = self._gan_refine(panel_bgr, (px, py), None)
                # 取并集，保留两个模型的优点
                fg_mask = cv2.bitwise_or(fg_mask, fg_refined)
                fg_mask = self._closing(fg_mask, kernel_size=11)
                fg_mask = self._fill_holes(fg_mask)

                # 重新拆分连通域（加入 GAN 新抠出来的部分）
                num, labels, stats, _ = cv2.connectedComponentsWithStats(
                    fg_mask, connectivity=8
                )
                panel_chars = []
                for i in range(1, num):
                    x, y, w, h, area = stats[i]
                    if area < min_area:
                        continue
                    aspect = w / max(h, 1)
                    area_ratio_panel = area / panel_area
                    if aspect > 12 or aspect < 0.08:
                        continue
                    comp_mask = (labels == i).astype(np.uint8) * 255
                    if area_ratio_panel < 0.12 and 0.6 < aspect < 2.2:
                        contours_c, hierarchy_c = cv2.findContours(
                            comp_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
                        )
                        if hierarchy_c is not None:
                            num_holes = sum(1 for hh in hierarchy_c[0] if hh[2] != -1)
                            if num_holes >= 2:
                                continue
                    panel_chars.append({
                        'bbox_local': (x, y, w, h),
                        'area': area,
                        'mask_local': comp_mask,
                    })

            # ── 收集到整页 ──
            for pc in panel_chars:
                x, y, w, h = pc['bbox_local']
                full_mask = np.zeros((H, W), dtype=np.uint8)
                mh, mw = pc['mask_local'].shape
                full_mask[py:py + mh, px:px + mw] = pc['mask_local']

                all_characters.append({
                    'panel_idx': p_idx,
                    'bbox_global': (px + x, py + y, w, h),
                    'mask_global': full_mask,
                    'area_ratio': pc['area'] / img_area,
                })

        # ── 跨分镜合并碎片 ──
        all_characters = self._merge_cross_panel(all_characters, H, W)
        all_characters.sort(key=lambda c: c['area_ratio'], reverse=True)
        return all_characters

    def _merge_cross_panel(self, chars, H, W):
        """合并相邻分镜里属于同一人物的碎片（竖直方向同列）"""
        if len(chars) < 2:
            return chars

        used = [False] * len(chars)
        result = []
        for i in range(len(chars)):
            if used[i]:
                continue
            cur = chars[i]['mask_global'].copy()
            cx1, cy1, cw, ch = chars[i]['bbox_global']
            cur_box = (cx1, cy1, cx1 + cw, cy1 + ch)

            changed = True
            while changed:
                changed = False
                for j in range(i + 1, len(chars)):
                    if used[j]:
                        continue
                    ox, oy, ow, oh = chars[j]['bbox_global']
                    ob = (ox, oy, ox + ow, oy + oh)
                    h_overlap = not (cur_box[2] + 40 < ob[0] or ob[2] + 40 < cur_box[0])
                    v_overlap = not (cur_box[3] + 80 < ob[1] or ob[3] + 80 < cur_box[1])
                    if h_overlap and v_overlap:
                        cur_box = (
                            min(cur_box[0], ob[0]), min(cur_box[1], ob[1]),
                            max(cur_box[2], ob[2]), max(cur_box[3], ob[3]),
                        )
                        cur = cv2.bitwise_or(cur, chars[j]['mask_global'])
                        used[j] = True
                        changed = True
                        break

            # 最终合并后再补一次洞，保持 mask 完整
            cur = self._closing(cur, kernel_size=9)
            cur = self._fill_holes(cur)

            X1, Y1, X2, Y2 = cur_box
            area = cv2.countNonZero(cur)
            result.append({
                'bbox_global': (X1, Y1, X2 - X1, Y2 - Y1),
                'mask_global': cur,
                'area_ratio': area / (H * W),
            })

        return result


# ============================================================
#  Step 5 & 6  单独保存 + 单独上色
# ============================================================
class MangaColorizerWrapper:
    """薄封装，避免重复 set_image"""

    def __init__(self, device='cpu', size=576):
        from colorizator import MangaColorizator
        gen = ROOT_DIR / 'networks' / 'generator.zip'
        ext = ROOT_DIR / 'networks' / 'extractor.pth'
        print(f"[Colorizer] 加载 generator={gen}")
        self._model = MangaColorizator(device, str(gen), str(ext))
        self.device = device
        self.size = size

    def colorize(self, image_bgr: np.ndarray, size: Optional[int] = None) -> np.ndarray:
        sz = size or self.size
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        # 宽或高小于一定阈值时放大些，避免过小
        h, w = rgb.shape[:2]
        if min(h, w) < 128:
            scale = 256 / min(h, w)
            rgb = cv2.resize(rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_LINEAR)
        try:
            self._model.set_image(rgb, size=sz, apply_denoise=False)
            out = self._model.colorize()
        except Exception as e:
            print(f"    [warn] 上色失败: {e}")
            return image_bgr
        result = cv2.cvtColor(
            (out * 255).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR
        )
        # resize 回原始 crop 尺寸
        orig_h, orig_w = image_bgr.shape[:2]
        if result.shape[:2] != (orig_h, orig_w):
            result = cv2.resize(result, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        return result


# ============================================================
#  主流程
# ============================================================
def process_image(
    image_path: str,
    output_dir: str,
    do_colorize: bool = True,
    device: str = 'cpu',
    color_whole_page_fallback: bool = True,
) -> Optional[Dict]:
    """
    返回处理统计字典。color_whole_page_fallback=True 时，如果单人物上色
    失败（人物太小等），退化为整页上色 + 遮罩贴回。
    """
    stem = Path(image_path).stem
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'characters').mkdir(exist_ok=True)
    (out / 'characters_colored').mkdir(exist_ok=True)

    image = cv2.imread(str(image_path))
    if image is None:
        print(f"  [skip] 无法读取: {image_path}")
        return None

    H, W = image.shape[:2]
    print(f"\n{'='*60}")
    print(f"处理: {Path(image_path).name}   {W}×{H}")
    print(f"{'='*60}")

    # ── Step 1 分镜 ──
    panel_detector = PanelDetector()
    panels = panel_detector.detect(image)
    print(f"  [1] 分镜: {len(panels)}")

    panel_vis = image.copy()
    for idx, (px, py, pw, ph) in enumerate(panels):
        cv2.rectangle(panel_vis, (px, py), (px + pw, py + ph), (0, 220, 0), 3)
        cv2.putText(panel_vis, str(idx + 1), (px + 8, py + 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    cv2.imwrite(str(out / f'{stem}_01_panels.jpg'), panel_vis)

    # ── Step 2-4 提取人物（分镜内 rembg + 连通域 + 气泡过滤 + 跨分镜合并）──
    extractor = CharacterExtractor(min_area_ratio=0.008)
    raw_chars = extractor.extract_from_panels(image, panels)

    # 赋予全局索引
    all_characters = []
    for idx, c in enumerate(raw_chars):
        c['global_idx'] = idx
        all_characters.append(c)

    print(f"  [2-4] 人物: {len(all_characters)}")

    # 人物检测可视化：把每个人物的 mask 叠加到灰图上
    det_vis = cv2.cvtColor(
        cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR
    )
    colors_vis = [(0, 200, 255), (255, 120, 0), (0, 255, 180),
                  (255, 80, 160), (160, 120, 255), (255, 255, 0),
                  (0, 180, 255), (200, 80, 200)]
    for c in all_characters:
        X, Y, Wc, Hc = c['bbox_global']
        full_mask = c['mask_global']
        col = colors_vis[c['global_idx'] % len(colors_vis)]
        det_vis[full_mask > 0] = col
        cv2.rectangle(det_vis, (X, Y), (X + Wc, Y + Hc), col, 2)
        cv2.putText(det_vis, str(c['global_idx']), (X + 4, Y + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        c['full_mask'] = full_mask
    cv2.imwrite(str(out / f'{stem}_02_detections.jpg'), det_vis)

    # ── Step 5 单独保存每个人物 (透明 PNG) ──
    saved_rgba_paths = []
    for c in all_characters:
        X, Y, Wc, Hc = c['bbox_global']
        mask_full = c['mask_global']

        # 从原图裁出人物 bbox + 对应 mask
        pad = 8
        x1 = max(0, X - pad); y1 = max(0, Y - pad)
        x2 = min(W, X + Wc + pad); y2 = min(H, Y + Hc + pad)

        crop = image[y1:y2, x1:x2]
        cmask = mask_full[y1:y2, x1:x2]

        rgba = cv_to_cvrgba(crop, cmask)
        pil_rgba = Image.fromarray(cv2.cvtColor(rgba, cv2.COLOR_BGRA2RGBA))
        fname = f'{stem}_char{c["global_idx"]:02d}.png'
        save_path = out / 'characters' / fname
        pil_rgba.save(str(save_path))
        c['char_path'] = str(save_path)
        c['crop_bbox'] = (x1, y1, x2, y2)
        saved_rgba_paths.append(str(save_path))

    print(f"  [5] 独立人物 PNG: {len(saved_rgba_paths)}")

    # ── Step 6 单独上色 ──
    if do_colorize and len(all_characters) > 0:
        print(f"  [6] 单独上色中 ({device})...")
        colorizer = MangaColorizerWrapper(device=device)

        # 先整页做一遍上色，作为 fallback 背景
        whole_colored_bgr = None
        if color_whole_page_fallback:
            try:
                print("    整页上色作为兜底...")
                whole_colored_bgr = colorizer.colorize(image, size=576)
            except Exception as e:
                print(f"    整页上色失败: {e}")

        colored_chars = []
        for c in all_characters:
            x1, y1, x2, y2 = c['crop_bbox']
            mask_crop = c['full_mask'][y1:y2, x1:x2]

            # 把人物区域白底干净化（模拟干净线稿，有利于 GAN 上色）
            clean_crop = image[y1:y2, x1:x2].copy()
            clean_crop[mask_crop == 0] = 255

            colored_crop = colorizer.colorize(clean_crop, size=320)

            # 用 mask 混合：上色结果 × mask + 原图 × (1-mask)
            m = (mask_crop[:, :, None] / 255.0).astype(np.float32)
            orig_f = image[y1:y2, x1:x2].astype(np.float32)
            col_f = colored_crop.astype(np.float32)
            blended = (col_f * m + orig_f * (1 - m)).astype(np.uint8)
            c['colored_crop'] = blended
            c['colored_mask'] = mask_crop

            # 保存上色后的透明人物
            rgba_colored = cv_to_cvrgba(blended, mask_crop)
            pil_c = Image.fromarray(cv2.cvtColor(rgba_colored, cv2.COLOR_BGRA2RGBA))
            fname = f'{stem}_char{c["global_idx"]:02d}_colored.png'
            pil_c.save(str(out / 'characters_colored' / fname))
            c['colored_path'] = str(out / 'characters_colored' / fname)
            colored_chars.append(c)

        print(f"    成功上色: {len(colored_chars)}")

        # ── Step 7 合成结果 ──
        result = image.copy()   # 整页黑白，仅人物上色
        if whole_colored_bgr is not None:
            result_whole_grey_bg = image.copy()   # 背景保持黑白
        else:
            result_whole_grey_bg = None

        for c in colored_chars:
            x1, y1, x2, y2 = c['crop_bbox']
            mask_crop = c['colored_mask']
            blended = c['colored_crop']
            m = (mask_crop[:, :, None] / 255.0).astype(np.float32)

            # 合成 A：只给人物上色，其余保持黑白
            cur = result[y1:y2, x1:x2].astype(np.float32)
            result[y1:y2, x1:x2] = (blended.astype(np.float32) * m + cur * (1 - m)).astype(np.uint8)

            # 合成 B：整页上色 再 用人物 mask 叠加 —— 人物最鲜艳
            if whole_colored_bgr is not None:
                whole_crop = whole_colored_bgr[y1:y2, x1:x2].astype(np.float32)
                base_bw = image[y1:y2, x1:x2].astype(np.float32)
                # 人物区域用整页上色的结果（更自然），其余保持黑白
                result_whole_grey_bg[y1:y2, x1:x2] = (
                    whole_crop * m + base_bw * (1 - m)
                ).astype(np.uint8)

        cv2.imwrite(str(out / f'{stem}_03_chars_only_colored.jpg'), result)
        if result_whole_grey_bg is not None:
            cv2.imwrite(str(out / f'{stem}_04_char_colored_whole_ref.jpg'), result_whole_grey_bg)

        # 也保存整页上色作为参考
        if whole_colored_bgr is not None:
            cv2.imwrite(str(out / f'{stem}_05_whole_page_colored.jpg'), whole_colored_bgr)

        print(f"  [7] 合成完成")

    return {
        'file': Path(image_path).name,
        'panels': len(panels),
        'characters': len(all_characters),
    }


def main():
    parser = argparse.ArgumentParser(
        description='AI Cartoon Pro — 漫画人物精准提取 + 单独上色',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('-i', '--input', required=True, help='输入图片或目录')
    parser.add_argument('-o', '--output', default='output_colorize_v2', help='输出目录')
    parser.add_argument('-nd', '--no_colorize', dest='do_colorize',
                        action='store_false', help='只提取不上色')
    parser.add_argument('-g', '--gpu', action='store_true', help='用 CUDA')
    parser.add_argument('-s', '--size', type=int, default=576,
                        help='整页上色尺寸(必须32的倍数)')
    parser.set_defaults(do_colorize=True, gpu=False)
    args = parser.parse_args()

    device = 'cuda' if args.gpu else 'cpu'
    if args.gpu:
        import torch
        if not torch.cuda.is_available():
            print('[warn] CUDA 不可用，退回 CPU')
            device = 'cpu'

    exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
    p = Path(args.input)
    if p.is_dir():
        files = sorted([x for x in p.iterdir() if x.suffix.lower() in exts])
    elif p.is_file():
        files = [p]
    else:
        print(f'错误：路径不存在 — {args.input}')
        sys.exit(1)

    # 跳过之前自己生成的上色文件，避免二次处理
    files = [f for f in files if '_colorized' not in f.stem.lower()]

    print(f"\n共 {len(files)} 张待处理  device={device}")
    results = []
    for fp in files:
        r = process_image(str(fp), args.output,
                           do_colorize=args.do_colorize,
                           device=device)
        if r:
            results.append(r)

    print(f"\n{'='*60}")
    print(f"全部完成！{len(results)} 张 → {args.output}")
    for r in results:
        print(f"  {r['file']:30s}  panels={r['panels']}  chars={r['characters']}")


if __name__ == '__main__':
    main()
