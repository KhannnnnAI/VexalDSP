# Unified Tri-Native Build Script: Rust (audiosr_ffi.dll + audiosr_native.pyd) -> C# Avalonia 12 (.NET 10)
$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$NativeDir = Join-Path $RepoRoot "native_core"
$VenvDir = Join-Path $RepoRoot "venv"
$SlnPath = Join-Path $RepoRoot "desktop_app\AudioSR.Studio.sln"

$env:PATH = "$env:USERPROFILE\.cargo\bin;" + $env:PATH
$env:VIRTUAL_ENV = $VenvDir

Write-Host "=======================================================" -ForegroundColor Cyan
Write-Host "  AUDIOSR STUDIO TRI-NATIVE BUILD (RUST + C# + PYTHON) " -ForegroundColor Cyan
Write-Host "=======================================================" -ForegroundColor Cyan

Write-Host "`n[1/3] Building Rust FFI DLL (audiosr_ffi.dll, Release AVX2+FMA)..." -ForegroundColor Yellow
Push-Location $NativeDir
try {
    cargo build --release -p audiosr-ffi
    if ($LASTEXITCODE -ne 0) { throw "cargo build audiosr-ffi failed" }

    Write-Host "`n[2/3] Building & Installing Rust Python Extension (audiosr_native.pyd) into venv..." -ForegroundColor Yellow
    & (Join-Path $VenvDir "Scripts\maturin.exe") develop --release -m "crates/audiosr-py/Cargo.toml"
    if ($LASTEXITCODE -ne 0) { throw "maturin develop failed" }
}
finally {
    Pop-Location
}

Write-Host "`n[3/3] Building C# Avalonia 12 Desktop Studio (.NET 10 Release)..." -ForegroundColor Yellow
dotnet build $SlnPath -c Release
if ($LASTEXITCODE -ne 0) { throw "dotnet build failed" }

Write-Host "`n[OK] Verifying Rust Core + Python Sidecar + C# Binaries..." -ForegroundColor Green
& (Join-Path $VenvDir "Scripts\python.exe") -c "import audiosr_native; print('Python Native:', audiosr_native.engine_info())"
Get-Item (Join-Path $RepoRoot "desktop_app\AudioSR.Studio\bin\Release\net10.0\AudioSR.Studio.exe"),
         (Join-Path $RepoRoot "desktop_app\AudioSR.Studio\bin\Release\net10.0\audiosr_ffi.dll") |
    Format-Table Name, Length, LastWriteTime

Write-Host "`nBUILD COMPLETE! Launch via Launch_AudioSR_Studio.bat" -ForegroundColor Green
