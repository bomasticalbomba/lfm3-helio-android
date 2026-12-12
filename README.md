# LFM3-1.7B Android APK Project (MediaTek Helio G81-Ultra)

This folder builds a native **arm64-v8a** Android `.apk` embedding `lfm3_helio_g81.c` compiled for ARMv8.2-A with FP16 (`-march=armv8.2-a+fp16`) and tuned for Cortex-A75 (`-mtune=cortex-a75`), with zero-copy `mmap` loading directly from Android's Downloads picker.

## Option 1: Build APK via GitHub Actions (No Android Studio Needed)
1. Unzip this folder on your PC.
2. Create a new repository on GitHub and push all files (including `.github/workflows/build-apk.yml`).
3. Open your GitHub repository → **Actions** tab → click **Build Android APK** → **Run workflow** (or wait for the automatic build after pushing).
4. When finished, download **`lfm3-helio-g81-debug-apk`** (`app-debug.apk`) and send it to your phone (e.g., via WhatsApp or USB).

## Option 2: Build Locally in Android Studio
Open this folder in Android Studio on your PC and select **Build → Build Bundle(s) / APK(s) → Build APK(s)**.

## Preparing Your Model File
Convert Hugging Face `LFM3-1.7B` or `LFM3-1.7B-Heretic` weights on your PC:
```bash
pip install numpy
python3 tools/convert_lfm3.py ./LFM3-1.7B-Heretic lfm3-1.7b-q4.bin
```
Copy `lfm3-1.7b-q4.bin` (~970 MB) to your phone's **Downloads** folder, open **LFM3 Chat**, tap **Import** (top right), and pick the file.
