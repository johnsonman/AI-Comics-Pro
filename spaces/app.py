# -*- coding: utf-8 -*-
"""
AI Comics Pro — Hugging Face Spaces Entry Point
================================================
部署: 直接将整个仓库推送到 HF Spaces 即可
硬件: T4 GPU (free tier) — spaces.yml 已配置

功能: 自动下载缺失权重 → 启动 Gradio → 用户上传漫画 → 查看端到端可视化
"""
import os
import sys
import subprocess
from pathlib import Path

# ── 第零步: 确保我们在项目根目录 ──
ROOT = Path(__file__).resolve().parent
# 兼容: 如果 spaces/app.py 被放在 spaces/ 子目录, 自动往上一级
if (ROOT / "spaces").exists() and (ROOT.parent / "character_extract_colorize.py").exists():
    ROOT = ROOT.parent

os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
print(f"[init] ROOT = {ROOT}")


# ============================================================
#  权重自动下载
# ============================================================
def _download_weights():
    """
    检查并下载 MangaColorizator GAN 权重
    优先级: HF Hub → GitHub Release → Google Drive 直链
    """
    net_dir = ROOT / "networks"
    net_dir.mkdir(exist_ok=True)
    gen_path = net_dir / "generator.zip"

    if gen_path.exists() and gen_path.stat().st_size > 50 * 1024 * 1024:
        print(f"[weights] ✅ generator.zip 已存在 ({gen_path.stat().st_size // (1024*1024)} MB)")
        return True

    print("[weights] ⏳ generator.zip 未找到, 开始下载...")
    urls = [
        # 备选 1: 上传到 HF Hub 后的链接
        "https://huggingface.co/johnsonman/AI-Comics-Pro-weights/resolve/main/generator.zip",
        # 备选 2: 我们自己 GitHub release (需要先创建)
        "https://github.com/johnsonman/AI-Comics-Pro/releases/download/v1.0/generator.zip",
        # 备选 3: MangaColorizator 原始 Google Drive
    ]

    for url in urls:
        try:
            print(f"  尝试: {url[:80]}...")
            import urllib.request
            import ssl
            ctx = ssl.create_default_context()
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE

            def _progress(block_num, block_size, total_size):
                downloaded = block_num * block_size / (1024 * 1024)
                total = total_size / (1024 * 1024) if total_size > 0 else 0
                pct = downloaded / total * 100 if total else 0
                print(f"\r  下载中: {downloaded:.1f}/{total:.1f} MB ({pct:.0f}%)", end="", flush=True)

            urllib.request.urlretrieve(url, gen_path, _progress)
            print()
            if gen_path.exists() and gen_path.stat().st_size > 50 * 1024 * 1024:
                print(f"[weights] ✅ 下载成功: {gen_path.stat().st_size // (1024*1024)} MB")
                return True
            gen_path.unlink(missing_ok=True)
        except Exception as e:
            print(f"  ✗ 失败: {str(e)[:80]}")
            continue

    print("[weights] ⚠️ 所有下载源均失败, 将尝试仅使用 CPU 提取(不上色)")
    return False


_download_weights()

# ── rembg 模型: 首次使用时自动下载到 ~/.rembg/models/ ──
print("[init] rembg 模型将在首次处理时自动下载 (u2net + isnet-general-use)")


# ============================================================
#  导入核心模块 (延迟到权重就绪后)
# ============================================================
import numpy as np
import cv2
from PIL import Image
import gradio as gr

from character_extract_colorize import (
    PanelDetector,
    CharacterExtractor,
    MangaColorizerWrapper,
    cv_to_pil,
    cv_to_cvrgba,
)


# ── 全局单例 ──
_panel_detector = None
_extractor = None
_colorizer = None


def _ensure_models(device: str = "cuda", do_gan: bool = True):
    global _panel_detector, _extractor, _colorizer
    if _panel_detector is None:
        print("[model] 加载 PanelDetector (OpenCV)...")
        _panel_detector = PanelDetector()
    if _extractor is None:
        print(f"[model] 加载 CharacterExtractor (isnet-general-use + u2net)...")
        _extractor = CharacterExtractor(
            primary_model="isnet-general-use",
            secondary_model="u2net",
            min_area_ratio=0.008,
            do_gan_refine=do_gan,
        )
    if _colorizer is None:
        print(f"[model] 加载 MangaColorizerWrapper ({device})...")
        try:
            _colorizer = MangaColorizerWrapper(device=device)
            print("[model] ✅ 上色模型就绪")
        except Exception as e:
            print(f"[model] ⚠️ 上色模型加载失败: {e}")
            _colorizer = None


# ============================================================
#  核心处理 (复用 webui.py 逻辑, 简化版)
# ============================================================
def run_pipeline(image, do_colorize=True, do_gan_refine=True, device="cuda"):
    if image is None:
        return "⚠️ 请先上传漫画图片", []

    _ensure_models(device)
    if _extractor is not None:
        _extractor.do_gan_refine = do_gan_refine

    img_bgr = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    H, W = img_bgr.shape[:2]
    outputs = []
    status = []

    outputs.append(("① 原始漫画", image.convert("RGB")))

    # 分镜
    panels = _panel_detector.detect(img_bgr)
    panel_vis = img_bgr.copy()
    for idx, (px, py, pw, ph) in enumerate(panels):
        cv2.rectangle(panel_vis, (px, py), (px + pw, py + ph), (0, 220, 0), 3)
        cv2.putText(panel_vis, str(idx + 1), (px + 10, py + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    outputs.append(("② 分镜检测", cv_to_pil(panel_vis)))
    status.append(f"分镜: {len(panels)}")

    # 人物提取
    _extractor.do_gan_refine = do_gan_refine
    chars = _extractor.extract_from_panels(img_bgr, panels)
    status.append(f"人物: {len(chars)}")

    det_vis = cv2.cvtColor(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    colors = [(0, 200, 255), (255, 120, 0), (0, 255, 180),
              (255, 80, 160), (160, 120, 255), (255, 255, 0)]
    for idx, c in enumerate(chars):
        col = colors[idx % len(colors)]
        det_vis[c['mask_global'] > 0] = col
        x, y, w, h = c['bbox_global']
        cv2.rectangle(det_vis, (x, y), (x + w, y + h), col, 2)
        cv2.putText(det_vis, str(idx), (x + 4, y + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    outputs.append(("③ 人物提取 + Mask", cv_to_pil(det_vis)))

    # 独立人物 PNG
    for idx, c in enumerate(chars):
        x, y, w, h = c['bbox_global']
        pad = 8
        x1, y1 = max(0, x - pad), max(0, y - pad)
        x2, y2 = min(W, x + w + pad), min(H, y + h + pad)
        crop = img_bgr[y1:y2, x1:x2]
        cmask = c['mask_global'][y1:y2, x1:x2]
        rgba = cv_to_cvrgba(crop, cmask)
        pil_rgba = Image.fromarray(cv2.cvtColor(rgba, cv2.COLOR_BGRA2RGBA))
        outputs.append((f"④-{idx} 独立人物 #{idx}", pil_rgba))

    # 上色
    if do_colorize and _colorizer is not None:
        status.append(f"上色: 进行中 ({device})")

        whole_colored = _colorizer.colorize(img_bgr, size=576)
        outputs.append(("⑤ 整页上色 (GAN)", cv_to_pil(whole_colored)))

        chars_only_colored = img_bgr.copy()
        char_colored_results = []

        for idx, c in enumerate(chars):
            x, y, w, h = c['bbox_global']
            pad = 8
            x1, y1 = max(0, x - pad), max(0, y - pad)
            x2, y2 = min(W, x + w + pad), min(H, y + h + pad)
            clean_crop = img_bgr[y1:y2, x1:x2].copy()
            clean_crop[c['mask_global'][y1:y2, x1:x2] == 0] = 255

            colored_crop = _colorizer.colorize(clean_crop, size=320)
            cmask = c['mask_global'][y1:y2, x1:x2]
            m = (cmask[:, :, None] / 255.0).astype(np.float32)
            orig_f = img_bgr[y1:y2, x1:x2].astype(np.float32)
            col_f = colored_crop.astype(np.float32)
            blended = (col_f * m + orig_f * (1 - m)).astype(np.uint8)

            cur = chars_only_colored[y1:y2, x1:x2].astype(np.float32)
            chars_only_colored[y1:y2, x1:x2] = (blended.astype(np.float32) * m + cur * (1 - m)).astype(np.uint8)

            rgba_c = cv_to_cvrgba(blended, cmask)
            pil_c = Image.fromarray(cv2.cvtColor(rgba_c, cv2.COLOR_BGRA2RGBA))
            outputs.append((f"⑥-{idx} 上色人物 #{idx}", pil_c))
            char_colored_results.append((idx, blended, cmask, x1, y1, x2, y2))

        outputs.append(("⑦ 仅人物上色（背景黑白）", cv_to_pil(chars_only_colored)))

        if whole_colored is not None:
            hybrid = whole_colored.copy()
            for idx, blended, cmask, x1, y1, x2, y2 in char_colored_results:
                m = (cmask[:, :, None] / 255.0).astype(np.float32)
                bg = whole_colored[y1:y2, x1:x2].astype(np.float32)
                fg = blended.astype(np.float32)
                hybrid[y1:y2, x1:x2] = (fg * m + bg * (1 - m)).astype(np.uint8)
            outputs.append(("⑧ 最终合成（最鲜艳）", cv_to_pil(hybrid)))

        status.append("上色: ✅ 完成")
    elif do_colorize:
        status.append("上色: ⚠️ 上色模型未就绪, 跳过")

    return "  |  ".join(status), outputs


# ============================================================
#  Gradio 界面 (HF Spaces 风格)
# ============================================================
TITLE_HTML = """
<div style="text-align:center;margin-bottom:15px;">
  <h1 style="margin:0;font-size:2.2em;background:linear-gradient(90deg,#ff6b6b,#4ecdc4,#45b7d1);
             -webkit-background-clip:text;-webkit-text-fill-color:transparent;">
    🎨 AI Comics Pro
  </h1>
  <p style="color:#888;margin:5px 0 0;font-size:0.95em;">
    漫画人物精准提取 · 四重补全 · GAN 单独上色 · 实时可视化
  </p>
  <a href="https://github.com/johnsonman/AI-Comics-Pro" target="_blank"
     style="display:inline-block;margin-top:8px;padding:4px 12px;background:#24292e;color:#fff;
            border-radius:20px;font-size:0.85em;text-decoration:none;">
     ⭐ GitHub Repo
  </a>
</div>
"""


def build_ui():
    # HF Spaces 默认用 GPU
    default_device = "cuda" if os.environ.get("SPACE_GPU", "1") else "cpu"

    with gr.Blocks(title="AI Comics Pro", theme=gr.themes.Soft()) as demo:
        gr.HTML(TITLE_HTML)

        with gr.Row():
            with gr.Column(scale=1, min_width=320):
                input_image = gr.Image(label="📥 上传黑白漫画页", type="pil", height=380)

                gr.Markdown("### ⚙️ 参数")
                do_colorize = gr.Checkbox(True, label="🎨 GAN 上色")
                do_gan_refine = gr.Checkbox(True, label="🔧 GAN 二次抠图补全")
                device = gr.Radio(
                    choices=["cuda", "cpu"],
                    value=default_device,
                    label="🚀 设备",
                    info="GPU 快 10x+",
                )

                run_btn = gr.Button("🚀 开始处理", variant="primary", size="lg")

                status_box = gr.Textbox(
                    label="📝 状态", lines=3, interactive=False,
                    value="等待上传漫画...",
                )

            with gr.Column(scale=2):
                gallery = gr.Gallery(
                    label="🖼️ 处理结果",
                    columns=2, rows="auto", height="auto",
                    object_fit="contain", preview=True,
                )

        run_btn.click(
            fn=run_pipeline,
            inputs=[input_image, do_colorize, do_gan_refine, device],
            outputs=[status_box, gallery],
        )

    return demo


if __name__ == "__main__":
    demo = build_ui()
    demo.queue().launch(server_name="0.0.0.0", server_port=7860)
