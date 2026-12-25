# MODL Android App (`ae.n71.modl`)

Zero-Gradle, zero-external-dependency Android proof-of-concept app running **MODL - 25M** completely offline through the Pure-Rust JNI harness (`mobile/guardian_rs/src/jni.rs`).

## Features
- **Background Message Protection (`android:process=":shield"`):** Isolated `NotificationListenerService` combining a sub-millisecond Rust fast guard with on-device 8-bit Dual Flash Engram + `shield_5class.glora` scoring (~42 MiB background Total PSS on a 4 GB RAM Android device; `minSdk 26`, `targetSdk 34`, verified on Android 14–17).
- **Live Monitor Tab:** Sharp, flat, jargon-free activity log displaying every scanned message with its sender, source app, verdict, and outcome, plus tap-to-expand details and long-press copy.
- **Manual Check and Device Settings:** Offline message checking plus 1-token routing (`router_4class.glora`) and 18-class Android Settings navigation (`android_ops_18class.glora`) in English and Arabic.

## Build (Zero Gradle)

Requires Android SDK Platform 34 + Build-Tools 34.0.0 + Android NDK, JDK 11+, Python 3.10+, and Rust with target `x86_64-linux-android` (emulator) or `aarch64-linux-android` (physical ARM64 phone).

```powershell
# 1. Download the 7 Pure-Rust binary assets from Hugging Face
hf download N71-AE/MODL-25M --include "rust/*" --local-dir modl_25m_rust

# 2. Build & sign the Android APK (use -Abi arm64-v8a for physical phones or x86_64 for emulators)
.\mobile\android\modl_demo\build_apk.ps1 -ModelDir .\modl_25m_rust -Abi arm64-v8a
```
