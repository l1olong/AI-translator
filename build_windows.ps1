# Build standalone Windows desktop executable for VoxFlow UA
$ErrorActionPreference = "Stop"
$ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectDir

$VenvPy = Join-Path $ProjectDir ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPy)) {
    throw "Virtual environment not found at $VenvPy"
}

Write-Host "Building VoxFlow UA standalone Windows bundle..." -ForegroundColor Cyan

# Include faster-whisper bundled Silero VAD ONNX assets
$FwAssets = & $VenvPy -c "import pathlib, faster_whisper; print(pathlib.Path(faster_whisper.__file__).parent / 'assets')"

& $VenvPy -m PyInstaller `
    --noconfirm `
    --clean `
    --windowed `
    --name "VoxFlowUA" `
    --add-data "$FwAssets;faster_whisper/assets" `
    --collect-submodules "faster_whisper" `
    --collect-submodules "ctranslate2" `
    --collect-submodules "edge_tts" `
    --collect-submodules "keyring" `
    --hidden-import "pyaudiowpatch" `
    --hidden-import "sounddevice" `
    --hidden-import "onnxruntime" `
    --hidden-import "pyttsx3.drivers" `
    --hidden-import "pyttsx3.drivers.sapi5" `
    --hidden-import "comtypes" `
    --hidden-import "av" `
    --exclude-module "PySide6.QtWebEngine" `
    --exclude-module "PySide6.QtWebEngineCore" `
    --exclude-module "PySide6.QtWebEngineWidgets" `
    --exclude-module "PySide6.QtPdf" `
    --exclude-module "PySide6.QtQml" `
    --exclude-module "PySide6.QtQuick" `
    --exclude-module "tkinter" `
    "run.py"

if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller build failed with exit code $LASTEXITCODE"
}

# Copy NVIDIA CUDA runtime DLLs (cuBLAS / cuDNN / NVRTC) so standalone EXE keeps GPU acceleration
$NvidiaSrc = Join-Path $ProjectDir ".venv\Lib\site-packages\nvidia"
$NvidiaDst = Join-Path $ProjectDir "dist\VoxFlowUA\_internal\nvidia"
if (Test-Path $NvidiaSrc) {
    foreach ($sub in @("cublas", "cudnn", "cuda_nvrtc")) {
        $binSrc = Join-Path $NvidiaSrc "$sub\bin"
        if (Test-Path $binSrc) {
            $binDst = Join-Path $NvidiaDst "$sub\bin"
            New-Item -ItemType Directory -Force $binDst | Out-Null
            Copy-Item -Path (Join-Path $binSrc "*.dll") -Destination $binDst -Force
            Write-Host "Copied CUDA DLLs: $sub" -ForegroundColor DarkCyan
        }
    }
}

Write-Host ""
Write-Host "Build complete: $ProjectDir\dist\VoxFlowUA\VoxFlowUA.exe" -ForegroundColor Green
Write-Host "Run .\CreateShortcut.ps1 to add a Desktop shortcut." -ForegroundColor Yellow
