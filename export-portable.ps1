# ==========================================
# 一键打外发便携压缩包（不含任何个人账号 Token / 本地聊天与文档 / .venv）
# 运行完成后生成 dist/Colab-Qwen4-Studio-Portable.zip
# ==========================================
param(
    [string]$OutZip = ""
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ParentDir = Split-Path -Parent $ScriptDir
$WorkspaceRoot = if ($ParentDir) { Split-Path -Parent $ParentDir } else { "" }
$BridgeRoot = if ($WorkspaceRoot) { Join-Path $WorkspaceRoot "tools\colab-bridge" } else { "" }
$DistDir = Join-Path $ScriptDir "dist"
$StageDir = Join-Path $DistDir "stage\Colab-Qwen4-Studio"

if (-not $OutZip) {
    $OutZip = Join-Path $DistDir "Colab-Qwen4-Studio-Portable.zip"
}

Push-Location $ScriptDir
try {
    if (Test-Path (Join-Path $DistDir "stage")) {
        Remove-Item (Join-Path $DistDir "stage") -Recurse -Force
    }
    New-Item -ItemType Directory -Path $StageDir -Force | Out-Null

    foreach ($file in @("README.md", "ITERATION_LOG.md", "requirements.txt", "install.ps1", "export-portable.ps1", "create-shortcut.ps1", "run-gui.vbs", "run.ps1", "stop.ps1", ".gitignore")) {
        if (Test-Path (Join-Path $ScriptDir $file)) {
            Copy-Item (Join-Path $ScriptDir $file) -Destination (Join-Path $StageDir $file) -Force
        }
    }

    New-Item -ItemType Directory -Path (Join-Path $StageDir "config") -Force | Out-Null
    Copy-Item (Join-Path $ScriptDir "config\config.json") -Destination (Join-Path $StageDir "config\config.json") -Force

    New-Item -ItemType Directory -Path (Join-Path $StageDir "src") -Force | Out-Null
    Copy-Item (Join-Path $ScriptDir "src\*") -Destination (Join-Path $StageDir "src") -Recurse -Force

    New-Item -ItemType Directory -Path (Join-Path $StageDir "tests") -Force | Out-Null
    Copy-Item (Join-Path $ScriptDir "tests\*") -Destination (Join-Path $StageDir "tests") -Recurse -Force

    Get-ChildItem -Path $StageDir -Filter "__pycache__" -Recurse -Directory | Remove-Item -Recurse -Force
    Get-ChildItem -Path $StageDir -Filter "*.pyc" -Recurse -File | Remove-Item -Force

    # Bundle clean colab-bridge source skeleton (sibling workspace first, then repo vendor)
    $BridgeSrcDir = if ($BridgeRoot) { Join-Path $BridgeRoot "src" } else { "" }
    $BridgeCfgExample = if ($BridgeRoot) { Join-Path $BridgeRoot "config\config.example.json" } else { "" }
    if (-not ($BridgeSrcDir -and (Test-Path $BridgeSrcDir))) {
        $BridgeSrcDir = Join-Path $ScriptDir "vendor\colab-bridge\src"
        $BridgeCfgExample = Join-Path $ScriptDir "vendor\colab-bridge\config\config.example.json"
    }
    if ($BridgeSrcDir -and (Test-Path $BridgeSrcDir)) {
        $VendorBridgeSrc = Join-Path $StageDir "vendor\colab-bridge\src"
        $VendorBridgeCfg = Join-Path $StageDir "vendor\colab-bridge\config"
        New-Item -ItemType Directory -Path $VendorBridgeSrc -Force | Out-Null
        New-Item -ItemType Directory -Path $VendorBridgeCfg -Force | Out-Null
        Copy-Item (Join-Path $BridgeSrcDir "*.py") -Destination $VendorBridgeSrc -Force
        if ($BridgeCfgExample -and (Test-Path $BridgeCfgExample)) {
            Copy-Item $BridgeCfgExample -Destination (Join-Path $VendorBridgeCfg "config.example.json") -Force
        }
    }

    if (Test-Path $OutZip) { Remove-Item $OutZip -Force }
    Compress-Archive -Path "$StageDir\*" -DestinationPath $OutZip -CompressionLevel Optimal
    Remove-Item (Join-Path $DistDir "stage") -Recurse -Force
    Write-Host "[+] 已生成干净便携外发包: $OutZip" -ForegroundColor Green
} finally {
    Pop-Location
}
