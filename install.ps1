# ==========================================
# Colab Qwen4 Studio 一键装机脚本
# ==========================================
param(
    [switch]$AlsoDesktop
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvDir = Join-Path $ScriptDir ".venv"
$VenvPy = Join-Path $VenvDir "Scripts\python.exe"

function Find-PythonInterpreter {
    $cands = @()
    $uvDir = Join-Path $env:APPDATA "uv\python"
    if (Test-Path $uvDir) {
        $uvFound = Get-ChildItem -Path $uvDir -Filter "python.exe" -Recurse -ErrorAction SilentlyContinue |
            Where-Object { $_.FullName -match "3\.1[1-9]" } |
            Select-Object -First 1 -ExpandProperty FullName
        if ($uvFound) { $cands += $uvFound }
    }
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        foreach ($tag in @("-3.12", "-3.13", "-3.11", "-3")) {
            if (Get-Command py -ErrorAction SilentlyContinue) {
                $p = & py $tag -c "import sys; print(sys.executable)" 2>$null
                if ($LASTEXITCODE -eq 0 -and $p -and (Test-Path $p.Trim())) { $cands += $p.Trim() }
            }
        }
    } finally {
        $ErrorActionPreference = $prevEap
    }
    foreach ($name in @("python", "python3")) {
        $cmd = Get-Command $name -ErrorAction SilentlyContinue
        if ($cmd) { $cands += $cmd.Source }
    }
    foreach ($c in $cands) {
        if ($c -and (Test-Path $c)) { return $c }
    }
    throw "未找到 Python 3.11+。请先安装 Python 3.12 后重试。"
}

Push-Location $ScriptDir
try {
    if (-not (Test-Path $VenvPy)) {
        $pyExe = Find-PythonInterpreter
        Write-Host "[*] 正在创建隔离虚拟环境 (.venv): $pyExe" -ForegroundColor Cyan
        & $pyExe -m venv $VenvDir
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }

    Write-Host "[*] 正在安装桌面端依赖..." -ForegroundColor Yellow
    & $VenvPy -m pip install --upgrade pip -q
    & $VenvPy -m pip install -r (Join-Path $ScriptDir "requirements.txt")
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    $SiblingBridge = Join-Path (Split-Path -Parent $ScriptDir) "colab-bridge\src"
    $VendorBridge = Join-Path $ScriptDir "vendor\colab-bridge\src"
    if ((-not (Test-Path $SiblingBridge)) -and (Test-Path $VendorBridge)) {
        Write-Host "[*] 检测到独立便携模式：正在安装内置 Google Colab 桥接依赖..." -ForegroundColor Yellow
        & $VenvPy -m pip install "google-colab-cli>=0.8.0" "filelock>=3.12" "html2text>=2024.2" "nbformat>=5.9"
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }

    & (Join-Path $ScriptDir "create-shortcut.ps1") -AlsoDesktop:$AlsoDesktop
    Write-Host "`n[+] 安装完成！双击「启动 Colab Qwen4 Studio.lnk」即可打开桌面端。" -ForegroundColor Green
} finally {
    Pop-Location
}
