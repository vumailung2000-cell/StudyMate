$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

# 1. Kiem tra ket noi Tailscale va lay IP co dinh
$tsIp = (tailscale ip -4 2>$null).Trim()
if (-not $tsIp) {
    Write-Host "[!] Tailscale chua ket noi. Dang thu bat Tailscale..." -ForegroundColor Yellow
    tailscale up
    Start-Sleep -Seconds 2
    $tsIp = (tailscale ip -4 2>$null).Trim()
}

if (-not $tsIp) {
    Write-Host "[X] Khong lay duoc IP Tailscale. Hay mo ung dung Tailscale duoi khay he thong va dang nhap truoc." -ForegroundColor Red
    exit 1
}

# 2. Tat tien trinh uvicorn cu neu con chay ngam tren cong 8000
Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" |
    Where-Object { $_.CommandLine -match "uvicorn" } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force }

# 3. Hien thi thong tin truy cap
$url = "http://$($tsIp):8000/ui"
Write-Host "======================================================" -ForegroundColor Cyan
Write-Host " STUDYMATE DA SAN SANG QUA TAILSCALE (P2P TOC DO CAO)" -ForegroundColor Green
Write-Host " Link truy cap co dinh : $url" -ForegroundColor White
Write-Host " Link noi bo Wi-Fi     : http://192.168.21.11:8000/ui" -ForegroundColor Gray
Write-Host "======================================================" -ForegroundColor Cyan

# 4. Kich hoat moi truong ao va khoi dong may chu FastAPI
& ".\.venv\Scripts\Activate.ps1"
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000