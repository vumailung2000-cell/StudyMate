<#
.SYNOPSIS
  Khởi động StudyMate FastAPI (127.0.0.1:8000) song song với Cloudflare Quick Tunnel
  để tạo đường dẫn công khai https://*.trycloudflare.com truy cập từ mọi máy tính / điện thoại.
#>

param(
    [int]$Port = 8000
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    Write-Error "Không tìm thấy môi trường ảo tại $VenvPython. Hãy kiểm tra lại thư mục .venv."
    exit 1
}

function Resolve-Cloudflared {
    $cmd = Get-Command cloudflared -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }

    $candidates = @(
        (Join-Path $ProjectRoot "tools\cloudflared.exe"),
        "C:\Program Files\cloudflared\cloudflared.exe",
        "C:\Program Files (x86)\cloudflared\cloudflared.exe",
        "$env:LOCALAPPDATA\Microsoft\WinGet\Links\cloudflared.exe"
    )
    foreach ($c in $candidates) {
        if (Test-Path $c) { return $c }
    }

    $localBin = Join-Path $ProjectRoot "tools\cloudflared.exe"
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $localBin) | Out-Null
    $downloadUrl = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe"
    Write-Host "[StudyMate] Chưa tìm thấy cloudflared. Đang tải bản chính thức từ Cloudflare..." -ForegroundColor Yellow
    try {
        Invoke-WebRequest -Uri $downloadUrl -OutFile $localBin -UseBasicParsing
        if (Test-Path $localBin) {
            Write-Host "[StudyMate] Đã tải cloudflared thành công vào $localBin" -ForegroundColor Green
            return $localBin
        }
    } catch {
        Write-Host "[Lỗi] Không thể tự tải cloudflared. Bạn có thể cài nhanh bằng lệnh:" -ForegroundColor Red
        Write-Host "      winget install --id Cloudflare.cloudflared" -ForegroundColor Cyan
        throw
    }
}

$CloudflaredExe = Resolve-Cloudflared
$LocalUrl = "http://127.0.0.1:$Port"

Write-Host "`n============================================================" -ForegroundColor DarkGreen
Write-Host "  STUDYMATE — KHỞI ĐỘNG MÁY CHỦ & ĐƯỜNG DẪN WEB CÔNG KHAI" -ForegroundColor Green
Write-Host "============================================================" -ForegroundColor DarkGreen

Write-Host "[1/3] Đang khởi động FastAPI + Breeze ASR 25 tại $LocalUrl ..." -ForegroundColor Cyan
$ApiProc = Start-Process -FilePath $VenvPython `
    -ArgumentList "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "$Port" `
    -WorkingDirectory $ProjectRoot `
    -PassThru `
    -NoNewWindow

try {
    Write-Host "[2/3] Đang chờ Breeze ASR 25 nạp lên GPU (/health)..." -ForegroundColor Cyan
    $ready = $false
    for ($i = 0; $i -lt 60; $i++) {
        if ($ApiProc.HasExited) {
            throw "Tiến trình Uvicorn đã dừng sớm (mã thoát: $($ApiProc.ExitCode))."
        }
        try {
            $health = Invoke-RestMethod -Uri "$LocalUrl/health" -TimeoutSec 2
            if ($health.model_loaded -eq $true) {
                $ready = $true
                Write-Host "      -> Breeze ASR 25 đã sẵn sàng (device=$($health.device), compute=$($health.compute_type), beam=$($health.beam_size), opencc=$($health.opencc_config))" -ForegroundColor Green
                break
            }
        } catch {}
        Start-Sleep -Seconds 1
    }

    if (-not $ready) {
        Write-Warning "Chưa xác nhận được /health sau 60s, vẫn tiếp tục mở Cloudflare Tunnel..."
    }

    Write-Host "[3/3] Đang mở Cloudflare Quick Tunnel (nhấn Ctrl + C để đóng cả Tunnel và Server)..." -ForegroundColor Cyan
    Write-Host "      Hãy copy đường dẫn https://xxxx.trycloudflare.com xuất hiện bên dưới để gửi cho giảng viên/bạn học:`n" -ForegroundColor Yellow

    & $CloudflaredExe tunnel --url $LocalUrl
}
finally {
    if ($ApiProc -and -not $ApiProc.HasExited) {
        Write-Host "`n[StudyMate] Đang dừng máy chủ FastAPI (PID=$($ApiProc.Id))..." -ForegroundColor Yellow
        Stop-Process -Id $ApiProc.Id -Force -ErrorAction SilentlyContinue
    }
    Write-Host "[StudyMate] Đã đóng toàn bộ dịch vụ an toàn." -ForegroundColor Green
}
