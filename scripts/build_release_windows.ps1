#Requires -Version 5.1
$ErrorActionPreference = "Stop"

$RootDir  = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$BuildDir = Join-Path $RootDir "build-win"
$DistDir  = Join-Path $RootDir "dist"

$ProtocolHeader = Join-Path $RootDir "include\protocol.h"
$ProtocolText = Get-Content -Raw $ProtocolHeader
if ($ProtocolText -notmatch '#define\s+KNG_NATIVE_CLIENT_VERSION\s+"([^"]+)"') {
    throw "Could not parse KNG_NATIVE_CLIENT_VERSION from $ProtocolHeader."
}
$Version = $Matches[1]
Write-Host "[btcroo-win] Building btcroo-native v$Version (Windows x86_64 CUDA fatbin + pure-PTX ASM)..."

function Require-Tool {
    param([string]$Name)
    $cmd = Get-Command $Name -ErrorAction SilentlyContinue
    if (-not $cmd) {
        throw "Required tool '$Name' was not found on PATH."
    }
    return $cmd
}

$null = Require-Tool "nvcc"
$null = Require-Tool "ptxas"
$null = Require-Tool "cmake"
$null = Require-Tool "python"
$null = Require-Tool "cl"
$null = Require-Tool "dumpbin"

$nvccVersionOut = (& nvcc --version | Out-String)
if ($nvccVersionOut -notmatch 'release\s+(\d+)\.(\d+)') {
    throw "Could not parse CUDA version from 'nvcc --version':`n$nvccVersionOut"
}
$cudaVer = [version]"$($Matches[1]).$($Matches[2])"
if ($cudaVer -lt [version]"12.8") {
    throw "CUDA Toolkit >= 12.8 is required for sm_61..sm_120 release builds (found $cudaVer)."
}
Write-Host "[btcroo-win] CUDA Toolkit $cudaVer verified."

if (Test-Path $BuildDir) {
    Remove-Item -Recurse -Force $BuildDir
}

# Ensure no stale in-tree cuda_asm_embedded.h shadows the CMake build-dir generated header.
$StaleAsmHeader = Join-Path $RootDir "include\cuda_asm_embedded.h"
if (Test-Path $StaleAsmHeader) {
    Remove-Item -Force $StaleAsmHeader
}

$hasNinja = $null -ne (Get-Command "ninja" -ErrorAction SilentlyContinue)
if ($hasNinja) {
    Write-Host "[btcroo-win] Configuring Release build with Ninja..."
    & cmake -S $RootDir -B $BuildDir -G "Ninja" `
        -DCMAKE_BUILD_TYPE=Release `
        -DCMAKE_C_COMPILER=cl `
        -DCMAKE_CXX_COMPILER=cl `
        -DKNG_ENABLE_CUDA=ON
    if ($LASTEXITCODE -ne 0) { throw "CMake configure failed ($LASTEXITCODE)." }
    Write-Host "[btcroo-win] Building verify_parity, btcroo-bsgs, and btcroo-native..."
    & cmake --build $BuildDir --parallel --target verify_parity btcroo-bsgs btcroo-native
    if ($LASTEXITCODE -ne 0) { throw "CMake build failed ($LASTEXITCODE)." }
} else {
    Write-Host "[btcroo-win] Configuring Release build with Visual Studio 17 2022 (x64)..."
    & cmake -S $RootDir -B $BuildDir -G "Visual Studio 17 2022" -A x64 -DKNG_ENABLE_CUDA=ON
    if ($LASTEXITCODE -ne 0) { throw "CMake configure failed ($LASTEXITCODE)." }
    Write-Host "[btcroo-win] Building verify_parity, btcroo-bsgs, and btcroo-native (Release)..."
    & cmake --build $BuildDir --config Release --parallel --target verify_parity btcroo-bsgs btcroo-native
    if ($LASTEXITCODE -ne 0) { throw "CMake build failed ($LASTEXITCODE)." }
}

function Find-BuiltExe {
    param([string]$Name)
    $candidates = @(
        (Join-Path $BuildDir $Name),
        (Join-Path $BuildDir "Release\$Name")
    )
    $found = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $found) {
        throw "Expected built executable '$Name' not found under $BuildDir."
    }
    return $found
}

$VerifyExe = Find-BuiltExe "verify_parity.exe"
$NativeExe = Find-BuiltExe "btcroo-native.exe"
$BsgsExe   = Find-BuiltExe "btcroo-bsgs.exe"

Write-Host "[btcroo-win] Running 18-suite parity & Winsock2 bridge verification..."
Push-Location $RootDir
try {
    & $VerifyExe
    if ($LASTEXITCODE -ne 0) { throw "verify_parity.exe failed ($LASTEXITCODE)." }

    Write-Host "[btcroo-win] Running btcroo-native.exe --version and --selftest..."
    & $NativeExe --version
    if ($LASTEXITCODE -ne 0) { throw "btcroo-native.exe --version failed ($LASTEXITCODE)." }

    & $NativeExe --selftest
    if ($LASTEXITCODE -ne 0) { throw "btcroo-native.exe --selftest failed ($LASTEXITCODE)." }
} finally {
    Pop-Location
}

Write-Host "[btcroo-win] Checking PE64 DLL imports via dumpbin /dependents..."
$dumpOut = (& dumpbin /dependents $NativeExe | Out-String)
if ($LASTEXITCODE -ne 0) {
    throw "dumpbin /dependents failed ($LASTEXITCODE)."
}

$section = "none"
$regularImports = New-Object System.Collections.Generic.List[string]
$delayImports   = New-Object System.Collections.Generic.List[string]
foreach ($rawLine in ($dumpOut -split "`r?`n")) {
    $line = $rawLine.Trim()
    if ($line -match '^Image has the following dependencies:') {
        $section = "regular"
        continue
    }
    if ($line -match '^Image has the following delay load dependencies:') {
        $section = "delay"
        continue
    }
    if ($line -match '^Summary$' -or $line -match '^\d+\s+characteristics$') {
        $section = "none"
        continue
    }
    if ($line -match '^[A-Za-z0-9_.\-]+\.dll$') {
        if ($section -eq "regular") {
            $regularImports.Add($line)
        } elseif ($section -eq "delay") {
            $delayImports.Add($line)
        }
    }
}

Write-Host "[btcroo-win] Regular DLL imports: $($regularImports -join ', ')"
if ($delayImports.Count -gt 0) {
    Write-Host "[btcroo-win] Delay-load DLL imports: $($delayImports -join ', ')"
}
if ($regularImports.Count -eq 0) {
    throw "dumpbin /dependents parsed zero regular DLL imports."
}

$forbiddenPattern = '^(vcruntime.*|msvcp.*|ucrtbase.*|api-ms-win-crt-.*|concrt.*|cudart64_.*|nvcuda)\.dll$'
foreach ($dll in ($regularImports + $delayImports)) {
    if ($dll -imatch $forbiddenPattern) {
        throw "Forbidden non-OS/eager GPU DLL dependency detected: $dll"
    }
}
Write-Host "[btcroo-win] Standalone PE64 DLL hygiene gate: PASS"

if (-not (Test-Path $DistDir)) {
    New-Item -ItemType Directory -Path $DistDir | Out-Null
}

$PkgName   = "btcroo-native-v$Version-windows-x86_64"
$ZipName   = "$PkgName.zip"
$ZipPath   = Join-Path $DistDir $ZipName
$StageRoot = Join-Path $DistDir "stage-win"
$StageApp  = Join-Path $StageRoot $PkgName

if (Test-Path $StageRoot) { Remove-Item -Recurse -Force $StageRoot }
if (Test-Path $ZipPath)   { Remove-Item -Force $ZipPath }

New-Item -ItemType Directory -Path $StageApp | Out-Null
Copy-Item $NativeExe (Join-Path $StageApp "btcroo-native.exe")
Copy-Item $BsgsExe   (Join-Path $StageApp "btcroo-bsgs.exe")
Copy-Item (Join-Path $RootDir "README.md") (Join-Path $StageApp "README.md")
Copy-Item (Join-Path $RootDir "LICENSE")   (Join-Path $StageApp "LICENSE")

Compress-Archive -Path $StageApp -DestinationPath $ZipPath -CompressionLevel Optimal -Force
Remove-Item -Recurse -Force $StageRoot

$hashHex = (Get-FileHash -Algorithm SHA256 $ZipPath).Hash.ToLowerInvariant()
Write-Host "[btcroo-win] PASS: Staged $ZipPath"
Write-Host "[btcroo-win] SHA-256: $hashHex  $ZipName"
