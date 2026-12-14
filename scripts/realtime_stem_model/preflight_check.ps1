# Pre-Flight Readiness Verification Script (Plan 02 — Go / No-Go Gate)
$ErrorActionPreference = "Continue"
$root   = "f:\Project Code\versatile_audio_super_resolution-main"
$venvPy = "$root\venv\Scripts\python.exe"
$results = @()

function Add-Check($Gate, $Id, $Name, $Pass, $Detail) {
    $script:results += [PSCustomObject]@{
        Gate   = $Gate
        Id     = $Id
        Item   = $Name
        Status = if ($Pass) { "PASS" } else { "FAIL" }
        Detail = $Detail
    }
}

# GATE A: OS, Disk, SDKs, ORT DLL, Audio Bench
$build = [int](Get-ItemProperty "HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion").CurrentBuild
Add-Check "GATE-A" "CHK-1.1" "Windows Build >= 20348" ($build -ge 20348) "Build $build"

$freeF = [math]::Round((Get-PSDrive F).Free / 1GB, 1)
$freeC = [math]::Round((Get-PSDrive C).Free / 1GB, 1)
Add-Check "GATE-A" "CHK-1.3" "Disk F >= 15 GB" ($freeF -ge 15) "$freeF GB free"
Add-Check "GATE-B" "CHK-1.4" "Disk C >= 60 GB" ($freeC -ge 60) "$freeC GB free"

$dotnetVer = (dotnet --version 2>$null)
Add-Check "GATE-A" "CHK-2.1" ".NET SDK >= 10" ($dotnetVer -like "10.*") "$dotnetVer"

$rustcVer = (rustc --version 2>$null)
Add-Check "GATE-A" "CHK-2.2" "Rust Toolchain" ([bool]$rustcVer) "$rustcVer"

$ortDll = "$root\native_core\vendor\onnxruntime\win-x64\onnxruntime.dll"
$dmlDll = "$root\native_core\vendor\onnxruntime\win-x64\DirectML.dll"
$ortDetail = if (Test-Path $ortDll) { "$([math]::Round((Get-Item $ortDll).Length/1MB,1)) MB" } else { "MISSING" }
$dmlDetail = if (Test-Path $dmlDll) { "Vendor ($([math]::Round((Get-Item $dmlDll).Length/1MB,1)) MB)" } else { "System32 only" }
Add-Check "GATE-A" "CHK-3.1" "Native onnxruntime.dll" (Test-Path $ortDll) $ortDetail
Add-Check "GATE-A" "CHK-3.2" "Native DirectML.dll" ((Test-Path $dmlDll) -or (Test-Path "$env:WINDIR\System32\DirectML.dll")) $dmlDetail

$hasVbCable = [bool](Get-CimInstance Win32_SoundDevice | Where-Object { $_.Name -match "VB-Audio|CABLE" })
$vbDetail = if ($hasVbCable) { "Active" } else { "Run C:\Datasets\tools\VBCABLE\extracted\VBCABLE_Setup_x64.exe as Admin" }
Add-Check "GATE-A" "CHK-4.1" "VB-CABLE Installed" $hasVbCable $vbDetail

$imp44 = "$root\temp_audio\golden_live_bench\impulse_44100.wav"
$imp48 = "$root\temp_audio\golden_live_bench\impulse_48000.wav"
$sweep = "$root\temp_audio\golden_live_bench\sine_sweep_20_20k.wav"
Add-Check "GATE-A" "CHK-4.2" "Impulse & Sweep WAVs" ((Test-Path $imp44) -and (Test-Path $imp48) -and (Test-Path $sweep)) "golden_live_bench"

# GATE B: Python & Dataset & Teacher Models
if (Test-Path $venvPy) {
    $pyCheck = & $venvPy -c "
import importlib, torch
mods = ['onnx', 'onnxsim', 'onnxconverter_common']
ok_mods = [m for m in mods if importlib.util.find_spec(m)]
sdr_ok = any(importlib.util.find_spec(m) for m in ['fast_bss_eval', 'museval'])
print(f'{torch.cuda.is_available()}|{len(ok_mods)==len(mods)}|{sdr_ok}|missing={[m for m in mods if m not in ok_mods]}')
"
    $parts = $pyCheck -split '\|'
    Add-Check "GATE-B" "CHK-5.1" "PyTorch CUDA" ($parts[0] -eq "True") $parts[0]
    Add-Check "GATE-B" "CHK-5.2" "ONNX Export Tools" ($parts[1] -eq "True") $parts[3]
    Add-Check "GATE-B" "CHK-5.3" "SDR Eval (fast_bss_eval/museval)" ($parts[2] -eq "True") "Installed=$($parts[2])"
}

$uvrDir = "C:\Users\AI\AppData\Local\Programs\Ultimate Vocal Remover\models"
Add-Check "GATE-B" "CHK-6.1" "UVR Teacher Models" (Test-Path $uvrDir) $uvrDir

$musTrain = (Get-ChildItem "C:\Datasets\musdb18hq\train" -Directory -ErrorAction SilentlyContinue).Count
$musTest  = (Get-ChildItem "C:\Datasets\musdb18hq\test"  -Directory -ErrorAction SilentlyContinue).Count
Add-Check "GATE-B" "CHK-6.2" "MUSDB18-HQ (100/50)" ($musTrain -ge 100 -and $musTest -ge 50) "train=$musTrain, test=$musTest"

$refRepos = @("SCNet", "band_scnet_pytorch", "HS-TasNet") | Where-Object { Test-Path "C:\Datasets\ref_repos\$_" }
Add-Check "GATE-B" "CHK-6.3" "Reference Model Repos" ($refRepos.Count -eq 3) "$($refRepos.Count)/3 cloned"

# GATE C: Packaging
$inno = (Test-Path "C:\Program Files (x86)\Inno Setup 6\ISCC.exe") -or (Test-Path "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe") -or [bool](Get-Command ISCC.exe -ErrorAction SilentlyContinue)
Add-Check "GATE-C" "CHK-6.4" "Inno Setup 6" $inno "Installer compiler"

$results | Format-Table -AutoSize

foreach ($g in @("GATE-A", "GATE-B", "GATE-C")) {
    $fails = @($results | Where-Object { $_.Gate -eq $g -and $_.Status -eq "FAIL" }).Count
    $state = if ($fails -eq 0) { "GO (READY)" } else { "NO-GO ($fails missing)" }
    Write-Host ("{0}: {1}" -f $g, $state) -ForegroundColor $(if ($fails -eq 0) { "Green" } else { "Yellow" })
}
