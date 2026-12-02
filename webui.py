# -*- coding: utf-8 -*-
"""
AI Comics Pro — Web UI (Gradio)
================================
本地启动:   python webui.py
默认地址:   http://localhost:7860
"""
import os
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import cv2
from PIL import Image
import gradio as gr

# 让主脚本里的 import 工作
ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from character_extract_colorize import (  # noqa: E402
    PanelDetector,
    CharacterExtractor,
    MangaColorizerWrapper,
    cv_to_pil,
    cv_to_cvrgba,
)

# ── 全局单例，避免每次请求重新加载模型 ──
_panel_detector = None
_extractor = None
_colorizer = None


def _ensure_models(device: str = "cpu", do_gan: bool = True):
    global _panel_detector, _extractor, _colorizer
    if _panel_detector is None:
        _panel_detector = PanelDetector()
    if _extractor is None:
        _extractor = CharacterExtractor(
            primary_model="isnet-general-use",
            secondary_model="u2net",
            min_area_ratio=0.008,
            do_gan_refine=do_gan,
        )
    if _colorizer is None:
        try:
            _colorizer = MangaColorizerWrapper(device=device)
        except Exception as e:
            print(f"[warn] 加载上色模型失败: {e}")
            _colorizer = None


# ============================================================
#  核心处理函数
# ============================================================
def run_pipeline(image: Image.Image,
                 do_colorize: bool = True,
                 do_gan_refine: bool = True,
                 device: str = "cpu",
                 color_mode: str = "整页+人物精准合成",
                 ):
    """
    返回 (状态信息, [(标题, PIL.Image), ...])
    """
    if image is None:
        return "⚠️ 请先上传漫画图片", []

    _ensure_models(device)
    if _extractor is not None:
        _extractor.do_gan_refine = do_gan_refine

    # PIL → BGR
    img_bgr = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    H, W = img_bgr.shape[:2]

    outputs = []
    status = []

    # ── 原始 ──
    outputs.append(("① 原始漫画", image.convert("RGB")))

    # ── Step 1 分镜 ──
    panels = _panel_detector.detect(img_bgr)
    panel_vis = img_bgr.copy()
    for idx, (px, py, pw, ph) in enumerate(panels):
        cv2.rectangle(panel_vis, (px, py), (px + pw, py + ph), (0, 220, 0), 3)
        cv2.putText(panel_vis, str(idx + 1), (px + 10, py + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    outputs.append(("② 分镜检测", cv_to_pil(panel_vis)))
    status.append(f"分镜: {len(panels)}")

    # ── Step 2-4 人物提取 ──
    _extractor.do_gan_refine = do_gan_refine
    chars = _extractor.extract_from_panels(img_bgr, panels)
    status.append(f"人物: {len(chars)}")

    # 可视化人物 mask
    det_vis = cv2.cvtColor(
        cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR
    )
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

    # ── Step 5 独立人物 PNG ──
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

    # ── Step 6 上色 ──
    if do_colorize and _colorizer is not None:
        status.append(f"上色: 进行中 ({device})")

        whole_colored = None
        chars_only_colored = img_bgr.copy()
        char_colored_results = []

        # 先整页上色作为底图
        whole_colored = _colorizer.colorize(img_bgr, size=576)
        outputs.append(("⑤ 整页上色 (GAN)", cv_to_pil(whole_colored)))

        # 每个人物单独上色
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

            # chars_only_colored：只给人物上色，其余保持黑白
            cur = chars_only_colored[y1:y2, x1:x2].astype(np.float32)
            chars_only_colored[y1:y2, x1:x2] = (blended.astype(np.float32) * m + cur * (1 - m)).astype(np.uint8)

            # 人物独立上色透明 PNG
            rgba_c = cv_to_cvrgba(blended, cmask)
            pil_c = Image.fromarray(cv2.cvtColor(rgba_c, cv2.COLOR_BGRA2RGBA))
            outputs.append((f"⑥-{idx} 上色人物 #{idx}", pil_c))
            char_colored_results.append((idx, blended, cmask, x1, y1, x2, y2))

        # 合成 B：人物用单独上色 + 背景保持黑白
        outputs.append(("⑦ 仅人物上色（背景黑白）", cv_to_pil(chars_only_colored)))

        # 合成 C：人物单独上色 + 整页上色背景（最佳效果）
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
        status.append("上色: ⚠️ 上色模型未加载成功，跳过")
    else:
        status.append("上色: 已跳过")

    status_text = "  |  ".join(status)
    return status_text, outputs


# ============================================================
#  Gradio 界面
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
</div>
"""

SYS_INFO = f"""
```
📦 AI Comics Pro v1.0
🔗 Repo: github.com/johnsonman/AI-Comics-Pro
🖼️ Input: 任意尺寸黑白漫画页
🧠 Pipeline: 分镜 → ISNet+U2-Net 双模型抠图 → 形态学补洞 → GAN 二次抠图 → 连通域拆人 → 单独上色
⚡ 默认 CPU，勾选 GPU 需要本机装好 CUDA PyTorch
```
"""


def build_ui():
    with gr.Blocks(title="AI Comics Pro · Web UI", theme=gr.themes.Soft()) as demo:
        gr.HTML(TITLE_HTML)

        with gr.Row():
            # 左侧：输入 & 参数
            with gr.Column(scale=1, min_width=320):
                input_image = gr.Image(label="📥 上传漫画页", type="pil", height=380)

                gr.Markdown("### ⚙️ 处理参数")
                do_colorize = gr.Checkbox(True, label="🎨 启用上色 (GAN)")
                do_gan_refine = gr.Checkbox(True, label="🔧 启用 GAN 二次抠图补全")
                device = gr.Radio(
                    choices=["cpu", "cuda"],
                    value="cpu",
                    label="🚀 推理设备",
                    info="CUDA 需要本机装好 PyTorch + CUDA",
                )

                run_btn = gr.Button("🚀 开始处理", variant="primary", size="lg")

                with gr.Accordion("📚 使用说明 / 已知模型状态", open=False):
                    gr.Markdown(SYS_INFO)

                gr.Markdown("### 📝 状态")
                status_box = gr.Textbox(
                    label="", lines=3, interactive=False,
                    value="等待上传漫画图片...",
                )

            # 右侧：输出 Gallery
            with gr.Column(scale=2):
                gallery = gr.Gallery(
                    label="🖼️ 处理结果（点击大图查看）",
                    columns=2, rows="auto", height="auto",
                    object_fit="contain", preview=True,
                )

        # ── 事件 ──
        run_btn.click(
            fn=run_pipeline,
            inputs=[input_image, do_colorize, do_gan_refine, device],
            outputs=[status_box, gallery],
        )

        # 示例快捷测试
        with gr.Accordion("🧪 快速测试 — 点击示例图片即可运行", open=False):
            test_dir = ROOT / "Cartoon maskrcnn" / "images" / "test"
            examples = sorted([
                str(p) for p in test_dir.iterdir()
                if p.suffix.lower() in (".jpg", ".jpeg", ".png")
            ])[:6]
            if examples:
                gr.Examples(
                    examples=[[p] for p in examples],
                    fn=run_pipeline,
                    inputs=[input_image, do_colorize, do_gan_refine, device],
                    outputs=[status_box, gallery],
                    cache_examples=False,
                    label="示例漫画",
                )

    return demo


# ============================================================
#  启动
# ============================================================
def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--share", action="store_true",
                        help="生成公网可访问的 Gradio 链接")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    print(f"\n🎨 AI Comics Pro — Web UI 启动中...")
    print(f"   本地访问: http://localhost:{args.port}")
    print(f"   监听:    {args.host}")
    print()

    demo = build_ui()
    demo.queue().launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        debug=args.debug,
    )


if __name__ == "__main__":
    main()
