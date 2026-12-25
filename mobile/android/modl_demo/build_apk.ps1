<#
.SYNOPSIS
    Build & sign the zero-Gradle Android MODL - 25M APK (`ae.n71.modl`, minSdk 26, targetSdk 34).

.DESCRIPTION
    Compiles Pure-Rust JNI (`libguardian_rs.so`), packages the 7 Pure-Rust MODL - 25M binary
    assets (`modl-1-25m-q8_0.gslm`, Dual `.engram`, `.gtok`, and 3 `.glora` adapters) from
    `-ModelDir` (flat or under `rust/` / `adapters/`), compiles Android Java sources with
    `aapt2 + javac + d8`, and signs with `zipalign + apksigner`.

.EXAMPLE
    .\build_apk.ps1 -ModelDir .\modl_25m_rust -Abi x86_64
    .\build_apk.ps1 -ModelDir .\modl_25m_rust -Abi arm64-v8a
#>
param(
    [Parameter(Mandatory = $true)]
    [string]$ModelDir,

    [ValidateSet("x86_64", "arm64-v8a")]
    [string]$Abi = "x86_64",

    [ValidateSet("q8_0", "q4_0")]
    [string]$Quant = "q8_0",

    [string]$AndroidSdk = $(if ($env:ANDROID_HOME) { $env:ANDROID_HOME } elseif ($env:ANDROID_SDK_ROOT) { $env:ANDROID_SDK_ROOT } else { "" }),
    [string]$JavaHome = $(if ($env:JAVA_HOME) { $env:JAVA_HOME } else { "" }),
    [string]$BuildToolsVersion = "34.0.0",
    [string]$ApiLevel = "34",
    [int]$NdkApiLevel = 26,
    [string]$OutApk = ""
)

$ErrorActionPreference = "Stop"
$env:CUDA_VISIBLE_DEVICES = ""
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"

$appDir   = Split-Path -Parent $MyInvocation.MyCommand.Path
$repoRoot = (Resolve-Path (Join-Path $appDir "..\..\..")).Path
$rustDir  = Join-Path $repoRoot "mobile\guardian_rs"
$modelAbs = (Resolve-Path $ModelDir).Path

if (-not $AndroidSdk -or -not (Test-Path $AndroidSdk)) {
    throw "Android SDK not found. Pass -AndroidSdk <path> or set ANDROID_HOME."
}

$buildTools = Join-Path $AndroidSdk "build-tools\$BuildToolsVersion"
$androidJar = Join-Path $AndroidSdk "platforms\android-$ApiLevel\android.jar"
if (-not (Test-Path $androidJar)) { throw "Missing android.jar: $androidJar" }

$ndkRoot = Join-Path $AndroidSdk "ndk"
$ndkVerDir = Get-ChildItem $ndkRoot -Directory -ErrorAction SilentlyContinue | Sort-Object Name -Descending | Select-Object -First 1
if (-not $ndkVerDir) { throw "No Android NDK found under $ndkRoot" }
$ndkBin = Join-Path $ndkVerDir.FullName "toolchains\llvm\prebuilt\windows-x86_64\bin"

if (-not $JavaHome -or -not (Test-Path (Join-Path $JavaHome "bin\javac.exe"))) {
    $javacCmd = Get-Command javac -ErrorAction SilentlyContinue
    if ($javacCmd) {
        $JavaHome = (Split-Path -Parent (Split-Path -Parent $javacCmd.Source))
    } else {
        throw "JDK 11+ not found. Pass -JavaHome <path> or set JAVA_HOME."
    }
}
$jbrBin = Join-Path $JavaHome "bin"
$env:JAVA_HOME = $JavaHome

if ($Abi -eq "arm64-v8a") {
    $rustTarget = "aarch64-linux-android"
    $linkerEnv  = "CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER"
    $clangCmd   = Join-Path $ndkBin "aarch64-linux-android$NdkApiLevel-clang.cmd"
} else {
    $rustTarget = "x86_64-linux-android"
    $linkerEnv  = "CARGO_TARGET_X86_64_LINUX_ANDROID_LINKER"
    $clangCmd   = Join-Path $ndkBin "x86_64-linux-android$NdkApiLevel-clang.cmd"
}
if (-not (Test-Path $clangCmd)) {
    throw "NDK clang wrapper not found for NdkApiLevel=$NdkApiLevel : $clangCmd"
}

$cargoCmd = Get-Command cargo -ErrorAction SilentlyContinue
if (-not $cargoCmd) {
    $cargoCandidates = @()
    if ($env:CARGO_HOME) { $cargoCandidates += (Join-Path $env:CARGO_HOME "bin\cargo.exe") }
    if ($env:USERPROFILE) { $cargoCandidates += (Join-Path $env:USERPROFILE ".cargo\bin\cargo.exe") }
    foreach ($cc in $cargoCandidates) {
        if (Test-Path $cc) {
            $cargoBin = Split-Path -Parent $cc
            $env:PATH = "$cargoBin;$env:PATH"
            $cargoCmd = Get-Command cargo -ErrorAction SilentlyContinue
            break
        }
    }
}
if (-not $cargoCmd) { throw "Rust cargo not found in PATH, CARGO_HOME, or ~/.cargo/bin." }

$pythonCmd = Get-Command python -ErrorAction SilentlyContinue
if (-not $pythonCmd) { throw "Python not found in PATH (required for APK dex/so packaging)." }

$buildDir = Join-Path $appDir "build"
if (Test-Path $buildDir) { Remove-Item $buildDir -Recurse -Force }
$resFlat   = Join-Path $buildDir "res_flat"
$genDir    = Join-Path $buildDir "gen"
$objDir    = Join-Path $buildDir "obj"
$dexDir    = Join-Path $buildDir "dex"
$assetsDir = Join-Path $buildDir "assets\modl"
$libDir    = Join-Path $buildDir "lib\$Abi"
New-Item -ItemType Directory -Force -Path $resFlat, $genDir, $objDir, $dexDir, $assetsDir, $libDir | Out-Null

Write-Host "[1/6] Building Pure-Rust libguardian_rs.so ($rustTarget, NDK API $NdkApiLevel)..."
Set-Item -Path "Env:$linkerEnv" -Value $clangCmd
Push-Location $rustDir
try {
    & $cargoCmd.Source build --release --lib --target $rustTarget
    $cargoExit = $LASTEXITCODE
} finally {
    Pop-Location
}
if ($cargoExit -ne 0) { throw "cargo build failed with exit code $cargoExit" }
$rustSo = Join-Path $rustDir "target\$rustTarget\release\libguardian_rs.so"
Copy-Item $rustSo (Join-Path $libDir "libguardian_rs.so") -Force

Write-Host "[2/6] Staging 7 MODL (25M) $Quant release binary assets into APK assets/modl/..."
$baseCandidates = if ($Quant -eq "q8_0") {
    @("modl-1-25m-q8_0.gslm", "rust\modl-1-25m-q8_0.gslm", "modl_25m_q8_0.gslm")
} else {
    @("modl-1-25m-q4_0.gslm", "rust\modl-1-25m-q4_0.gslm", "modl_25m_q4_0.gslm", "modl_25m.gslm")
}
$assetSpecs = @(
    @($baseCandidates,                                                                               "modl_25m.gslm"),
    @(@("modl-1-25m_engram_entry.engram", "rust\modl-1-25m_engram_entry.engram", "modl_25m_engram_entry.engram"), "modl_25m_engram_entry.engram"),
    @(@("modl-1-25m_engram_mid.engram", "rust\modl-1-25m_engram_mid.engram", "modl_25m_engram_mid.engram"),       "modl_25m_engram_mid.engram"),
    @(@("modl-1-25m_tokenizer.gtok", "rust\modl-1-25m_tokenizer.gtok", "modl_25m_tokenizer.gtok"),                 "modl_25m_tokenizer.gtok"),
    @(@("adapters\shield_5class.glora", "rust\shield_5class.glora", "shield_5class.glora"),                        "shield_5class.glora"),
    @(@("adapters\router_4class.glora", "rust\router_4class.glora", "router_4class.glora"),                        "router_4class.glora"),
    @(@("adapters\android_ops_18class.glora", "rust\android_ops_18class.glora", "android_ops_18class.glora"),      "android_ops_18class.glora")
)
$manifestLines = @("quant=$Quant")
foreach ($spec in $assetSpecs) {
    $candidates = $spec[0]
    $dstName = $spec[1]
    $src = $null
    foreach ($cand in $candidates) {
        $p = Join-Path $modelAbs $cand
        if (Test-Path $p) { $src = $p; break }
    }
    if (-not $src) {
        throw "Missing MODL (25M) $Quant asset for $dstName under $modelAbs (tried: $($candidates -join ', '))"
    }
    $dstPath = Join-Path $assetsDir $dstName
    Copy-Item $src $dstPath -Force
    $sha = (Get-FileHash $dstPath -Algorithm SHA256).Hash.ToLowerInvariant().Substring(0, 16)
    $manifestLines += "$dstName=$sha"
    Write-Host ("    -> {0}  <=  {1} ({2:N2} MiB, sha256={3})" -f $dstName, (Split-Path -Leaf $src), ((Get-Item $src).Length / 1MB), $sha)
}
$manifestText = ($manifestLines -join "`n") + "`n"
[System.IO.File]::WriteAllText((Join-Path $assetsDir "asset_manifest.txt"), $manifestText, [System.Text.UTF8Encoding]::new($false))

Write-Host "[3/6] Compiling resources & linking base APK with aapt2..."
& "$buildTools\aapt2.exe" compile --dir (Join-Path $appDir "res") -o (Join-Path $buildDir "res.zip")
if ($LASTEXITCODE -ne 0) { throw "aapt2 compile failed!" }
$unalignedApk = Join-Path $buildDir "modl_unaligned.apk"
& "$buildTools\aapt2.exe" link `
    -I $androidJar `
    --manifest (Join-Path $appDir "AndroidManifest.xml") `
    -A (Join-Path $buildDir "assets") `
    --java $genDir `
    -0 .gslm -0 .engram -0 .glora -0 .gtok `
    -o $unalignedApk `
    (Join-Path $buildDir "res.zip")
if ($LASTEXITCODE -ne 0) { throw "aapt2 link failed!" }

Write-Host "[4/6] Compiling Java sources (JDK 11 bytecode) & dexing with d8..."
$javaFiles = @(Get-ChildItem -Path (Join-Path $appDir "src"), $genDir -Recurse -Filter "*.java" | ForEach-Object { $_.FullName })
& "$jbrBin\javac.exe" --release 11 -classpath $androidJar -d $objDir $javaFiles
if ($LASTEXITCODE -ne 0) { throw "javac failed!" }
$classFiles = @(Get-ChildItem -Path $objDir -Recurse -Filter "*.class" | ForEach-Object { $_.FullName })
& "$buildTools\d8.bat" --lib $androidJar --min-api 26 --output $dexDir $classFiles
if ($LASTEXITCODE -ne 0) { throw "d8 failed!" }

Write-Host "[5/6] Packaging classes.dex & lib/$Abi/libguardian_rs.so into APK..."
@'
import pathlib, sys, zipfile
apk_path, dex_path, so_path, abi = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]), sys.argv[4]
with zipfile.ZipFile(apk_path, "a") as zf:
    zf.write(dex_path, "classes.dex", compress_type=zipfile.ZIP_DEFLATED)
    zf.write(so_path, f"lib/{abi}/libguardian_rs.so", compress_type=zipfile.ZIP_STORED)
'@ | python - $unalignedApk (Join-Path $dexDir "classes.dex") (Join-Path $libDir "libguardian_rs.so") $Abi
if ($LASTEXITCODE -ne 0) { throw "APK zip packaging failed!" }

Write-Host "[6/6] Running zipalign & apksigner (v2/v3 APK Signature)..."
$alignedApk = Join-Path $buildDir "modl_aligned.apk"
$finalApk   = if ($OutApk) { $OutApk } else { Join-Path $appDir "MODL-25M-demo-$Abi.apk" }
& "$buildTools\zipalign.exe" -f -p 4 $unalignedApk $alignedApk
if ($LASTEXITCODE -ne 0) { throw "zipalign failed!" }

$keystore = Join-Path $appDir "debug.keystore"
if (-not (Test-Path $keystore)) {
    $prev = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    & "$jbrBin\keytool.exe" -genkeypair -keystore $keystore -storepass android -alias modldebug -keypass android -keyalg RSA -keysize 2048 -validity 10000 -dname "CN=MODL Debug,O=N71-AE,C=AE" 2>&1 | Out-Null
    $ErrorActionPreference = $prev
    if ($LASTEXITCODE -ne 0) { throw "keytool failed" }
}
$prev = $ErrorActionPreference; $ErrorActionPreference = "Continue"
& "$buildTools\apksigner.bat" sign --ks $keystore --ks-pass pass:android --key-pass pass:android --out $finalApk $alignedApk
if ($LASTEXITCODE -ne 0) { throw "apksigner sign failed" }
$verifyOut = & "$buildTools\apksigner.bat" verify --verbose $finalApk
if ($LASTEXITCODE -ne 0) { throw "apksigner verify failed" }
$verifyOut | Select-Object -First 8
$ErrorActionPreference = $prev

$sz = [math]::Round((Get-Item $finalApk).Length / 1MB, 2)
Write-Host "[DONE] Built signed Android APK: $finalApk ($sz MB)"
