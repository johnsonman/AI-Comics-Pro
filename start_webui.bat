@echo off
chcp 65001 >nul
title AI Comics Pro — Web UI

echo ============================================================
echo   🎨 AI Comics Pro — 漫画人物提取 + GAN 上色
echo   Web UI 一键启动
echo ============================================================
echo.

cd /d "%~dp0"

REM 检查 Python
where python >nul 2>nul
if %errorlevel% neq 0 (
    echo ❌ 未找到 Python, 请先安装 Python 3.9+
    pause
    exit /b 1
)

REM 检查依赖
python -c "import gradio, rembg, torch, cv2" >nul 2>nul
if %errorlevel% neq 0 (
    echo ⚠️  首次运行, 正在安装依赖...
    pip install gradio torch torchvision opencv-python Pillow rembg huggingface_hub onnxruntime
    if %errorlevel% neq 0 (
        echo ❌ 依赖安装失败, 请检查网络
        pause
        exit /b 1
    )
)

REM 启动
echo.
echo 🚀 启动 Web UI...
echo    本地地址: http://localhost:7860
echo    关闭此窗口即可停止
echo.
echo ============================================================

python webui.py --port 7860

pause
