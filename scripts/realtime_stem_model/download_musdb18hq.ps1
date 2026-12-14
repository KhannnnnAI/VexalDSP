# Download MUSDB18-HQ (Lossless 44.1 kHz WAV, ~22.7 GB) into C:\Datasets\musdb18hq
# Official Zenodo record 3338373 (free for research & development)
$ErrorActionPreference = "Stop"

$destDir = "C:\Datasets\musdb18hq"
$zipPath = "C:\Datasets\musdb18hq.zip"
$url     = "https://zenodo.org/records/3338373/files/musdb18hq.zip?download=1"

$freeC = [math]::Round((Get-PSDrive C).Free / 1GB, 1)
if ($freeC -lt 60) {
    Write-Error "Ổ C chỉ còn $freeC GB trống (cần ít nhất 60 GB cho zip + giải nén)."
    exit 1
}

New-Item -ItemType Directory -Force -Path $destDir | Out-Null

Write-Host "Bắt đầu tải MUSDB18-HQ (~22.7 GB) từ Zenodo..." -ForegroundColor Cyan
Write-Host "URL : $url"
Write-Host "Dest: $zipPath"
Write-Host "(Hỗ trợ tải tiếp nếu bị gián đoạn nhờ curl.exe -C -)" -ForegroundColor Yellow

# Use curl.exe built into Windows 10/11 for resumable download with progress bar
& curl.exe -L -C - --retry 5 --retry-delay 5 -o $zipPath $url
if ($LASTEXITCODE -ne 0) {
    Write-Error "Tải xuống thất bại (exit code $LASTEXITCODE). Chạy lại script để tải tiếp từ chỗ dừng."
    exit $LASTEXITCODE
}

Write-Host "Đang giải nén vào $destDir ..." -ForegroundColor Cyan
tar -xf $zipPath -C $destDir
if ($LASTEXITCODE -ne 0) {
    Write-Warning "tar lỗi, chuyển sang Expand-Archive..."
    Expand-Archive -Path $zipPath -DestinationPath $destDir -Force
}

$trainCount = (Get-ChildItem "$destDir\train" -Directory -ErrorAction SilentlyContinue).Count
$testCount  = (Get-ChildItem "$destDir\test"  -Directory -ErrorAction SilentlyContinue).Count
Write-Host "Hoàn tất! train=$trainCount tracks, test=$testCount tracks." -ForegroundColor Green
if ($trainCount -ge 100 -and $testCount -ge 50) {
    Write-Host "Bạn có thể xóa file nén $zipPath để giải phóng ~22.7 GB nếu muốn." -ForegroundColor Yellow
}
