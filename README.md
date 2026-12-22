Simple gguf LLM JoyCaption, Qwen3-Qwen4, Gemma4, Muse-Glimmer and others model loader for Comfy-UI.

# Why need this version?
This version was created to meet my requirements:
1. The model must support gguf (gguf models run faster than transformer models).
2. The model must support the Qwen3-VL, Qwen3, Qwen4, Gemma4 multimodal model.
3. The node should be easily adaptable to work with any new released model.
4. After running, the node must be completely cleared from memory, leaving no garbage behind. This is important. Next come very resource-intensive processes that require ALL the memory. (Yes, the model will have to be reloaded every time, but this is better than storing the model as dead weight while heavier tasks suffer from lack of memory and run slower).
In the latest update added a new `keep_vram` mode, which allows you to keep the model from being unloaded from memory. Convenient for small models and batch modes.
5. No auto-loaded models. You can use any models you already have (from LM Studio etc). Just simply specify their path on the disk to config. 

# Last update:

**Nightly (tests)**

- Added new backend Strata

<img width="526" height="581" alt="image" src="https://github.com/user-attachments/assets/f052187a-1586-4b40-8197-400823833303" />

- Fix Basalt configs
- Added new backend Basalt (only for RTX50xx)

<details>

<summary>History</summary>

**22.12.2026 - V4.0**

- New config: "moe_cache_size", "moe_cache_cpu_share", 
- New config: "batch_limit", "interrupt_mode", "image_content_key", "audio_content_key", "video_content_key".
- Qwen4 support (`chat_handler: "qwen4"`, requires `llama-cpp-python>=0.4.10`). Use the single GGUF with or sharded GGUF (-00001-of-00002), mmproj projector, and optionally an external MTP draft; The `Thinking & Template Parameters` group controls reasoning effort (`off`/`low`/`high`/`xhigh`, default `high`) and budget; the output node now has a `reasoning` socket. New console debug switches: `debug_reasoning`, `debug_native_log`, `debug_log_filters`.
- Add new batch modes.
- Add multimodal embedder.
- Support for a new generic handler.
- Group collapse redirects widget links to a fixed anchor point.
- Centralized chat handler selection + Unified streaming + Text prompt builder + Refactored text modes. Thanks @phazei
- Name-based serialization fix
- Native video mode with ffmpeg
- Memory-free endpoint for the cleanup button
- Add Qwen3-TTS audio output + configurations.
- Add `answer_delimiter` config.
- Add `streaming_mode`, refactor subprocess mode - the process is now interruptible.
- Add speculative decoding, requires `llama-cpp-python` version 0.4.3 or higher. 
- Add dynamic image, audio, video input, Add "user_prompt_template" input, Add "bypass" input
- New design for LLM Config
- **Added new configurator 🌐 LLM Config and 🌐 LLM Prompt Preset**
  
The new advanced configurator brings a completely redesigned configuration experience with the following advantages:

**Key Features:**

1. Built-in Preset Management - Direct access to JSON preset files from within ComfyUI. You can now add new models, delete, or rename presets without manually editing JSON files. The preset browser integrates seamlessly with save/rename/delete buttons right in the node interface.
2. Complete Parameter Access - All 73+ parameters currently supported by the system are available in one place. To prevent overwhelming users, parameters are organized into 9 collapsible groups (Model & Paths, Memory & Context, Sampling & Generation, etc.). Only essential parameters are visible by default; advanced settings remain hidden until needed.
3. Windows File Browser - For Windows users, dedicated Browse Model and Browse MMProj buttons allow selecting GGUF files from anywhere on your disk, not just ComfyUI's predefined folders. No more manual path typing!
4. Flexible Widget Layout - The configurator now supports easy rearrangement and insertion of new (future) parameter. Previously, adding a new parameter to the middle would displace all the others, corrupting old saves. With the new approach, this problem no longer exists.

<img width="1122" height="590" alt="image" src="https://github.com/user-attachments/assets/c960ccd4-c400-448e-8def-45cbb301a327" />

> 💡 **TIP:** If you need to move preset lists to the top level of the subgraph, use widgets of the LLM Inference node — they work in the classic Comfi-UI way.

- Added `words_to_ban` config (logit_bias).
- Added `📸 Simple Gif Maker` node.
- Added `📸 Load Video Fragment` node. What makes this node different from others? It can download a file of any size, but it does NOT copy it to the input folder. At the same time it has browse button, crop, resize and timeline.
- Added Bernini presets.
- Add `_user_prompt_template` functionality. Now you can modify the user_prompt using a specified template (the name of which matches the system_preset)
- Add `variables` input. You can now set any user placeholders in {} in the system and user prompts.
- Added autocomplete placeholders `width`, `height`, `image_num`, `ref_num`, `audio_num`, `frame_num`, `user_prompt`. By default, placeholder replase is disabled for backward compatibility. It can be enabled by passing user variables to the `variables` input (just like the config input) or by using `_user_prompt_template`, or by forcing it by entering `"enable_variables": true,` in config.
- Added the `add_image_id`, `add_audio_id`, and `add_frame_id` configurations, which allow you to number the corresponding content according to a specified template before inserting it.
- An additional configuration file has been added to the following path: `ComfyUI\user\SimpleQwenVL_configs\system_prompts_user.json`. 
- improvement of video input (part 1)
- fix UnicodeDecodeError error in subprocess
- add node `Ideogram 4 JSON Preview` and `Ideogram 4 JSON Swap XY Coordinates`
- present_penalty/presence_penalty issue
  
**16.06.2026 - V3.9**
- Fix f-string: unmatched caused by nested double quotes
- Fix disappearance of "\n" line breaks in `raw_mode`

**22.05.2026 - V3.8**
- Added example `qwen_vl_test_translate`
- Added modes: `save1`, `save2`, `save3`
- Added example `qwen_vl_test_image_storytaler`
- Added utils: `Simple Text To Batch`, `Simple Text Insert`, `Simple Text Replace`, `Simple Join Strings`
- Added simple LLM configurator
- Improved error output
  
**03.05.2026 - V3.7**
- Added `force_mmproj` settings.
- Added support for `n_cpu_moe`, `cpu_moe`. Requires llama_cpp_python update to 0.3.37+. See the limitations in the `Speed ​​test and memory overflow problem section` below.
- Standard parameter names are now supported
- Added debug calculate `token/sec`
- Added options for running encoder (to obtain `embeddings` or `conditioning`)
- Added video input (while llama.cpp doesn't have native support yet, you can pass a reduced set of frames, see example)
- Added audio input (see example)
- Added `split_mode` settings for multi GPU

**04.04.2026 - V3.6**
- Add Gemma4 support.
- Fix `raw_mode` in text mode.
  
**08.03.2026 - V3.5**
- TurboQuants feature (for now requires a fork of llama.cpp)
- Adding a new mode `"raw_mode": true` which allows you to set custom `prompt templates`. The Joycaption model now works correctly (see new configs below).
- Three execution modes have been added: `subprocess` — inference runs in a separate process (safe, isolated); `direct_clean` — in the main process with model unloading after each run; `keep_vram` — the model remains in VRAM for repeated use.
- Added `config_override` - the ability to add/override any configuration parameters via a text input directly in the node
- Integrated **json_repair** to automatically repair invalid JSON in `config_override` and `system_prompts_user.json`
- Expanded documentation on configuration fields and operating modes

**04.03.2026 - V3.2**
- Added support for Qwen3.5

</details>

# Basalt Engine: Installation & Configuration Guide

<details>

<summary> Basalt Engine: Installation & Configuration Guide</summary>

Basalt is a high-performance local inference engine optimized specifically for NVIDIA GPUs with the **Blackwell RTX 50xx architecture (sm_120)**. On supported hardware, it operates significantly faster than llama.cpp.

> ⚠️ **CURRENT LIMITATIONS:**
*Video input* is not currently supported.
*Audio input* is not currently supported.
Requires NVIDIA RTX 50xx (Blackwell) GPUs.

**1. Download and Installation**
- Go to the official Basalt repository/releases page: https://github.com/jesdga95/basalt
- Navigate to the **Releases** section and download the latest Windows archive (e.g., `basalt-v0.7.3-windows-x64.zip`).
- Extract the archive to a permanent location on your drive (e.g., `C:\AI\basalt` or `H:\src\basalt-v0.7.3-windows-x64`).
Note: The extracted root folder must contain the `bin` (with `basalt.exe`) and `serve` (Python server) subdirectories.

**2. Python Environment & Dependencies**
Basalt requires a Python environment to run its backend server. You can use the standalone Python embedded with ComfyUI or a separate system Python installation.

**Installing Dependencies:**
You must install the required packages from the `requirements.txt` file located inside the extracted Basalt folder.
> 💡 **TIP:** Avoid Downgrading ComfyUI Dependencies
The Basalt requirements.txt uses strict version pinning (`==`). To prevent accidentally downgrading core ComfyUI libraries to older versions, it is highly recommended to open `requirements.txt` in a text editor and change the `==` operators to `>=` before installing.

**Installation Command:**
Open your terminal/command prompt and run:

```
# If using ComfyUI's embedded Python:
path\to\ComfyUI\python_embeded\python.exe -m pip install -r path\to\basalt\requirements.txt

# If using system Python:
pip install -r path\to\basalt\requirements.txt
```

**3. Standalone Testing (Recommended)**
Before integrating with ComfyUI, it is highly recommended to test the Basalt server independently to ensure your environment, dependencies, and paths are configured correctly.
Create a file named `test_basalt.bat` in any folder, paste the following code, and adjust the paths to match your system:

```
@echo off
chcp 65001 >nul

:: ==========================================
:: CONFIGURE YOUR PATHS HERE
:: ==========================================
set PYTHON_EXE=I:\ComfyUI\python_embeded\python.exe
set BASALT_DIR=H:\src\basalt-v0.7.3-windows-x64
set MODEL_PATH=I:\LLM\qwen\Qwen4-35B-A3B-STQ-3.000bpw-16GB.basalt
set ENGINE_BIN=%BASALT_DIR%\bin\basalt.exe
:: ==========================================

cd /d "%BASALT_DIR%"

echo Starting Basalt server...
"%PYTHON_EXE%" -m serve.server ^
  --model "%MODEL_PATH%" ^
  --engine-bin "%ENGINE_BIN%" ^
  --port 8080 ^
  --kv int8 ^
  --max-context 8192

pause
```

**How to test:**
Run the `.bat` file.
Wait for the server to initialize and load the model (check the console output).
Open your browser and navigate to `http://127.0.0.1:8080/`. You should see the Basalt Web UI / Stats page.

**4. Integration with ComfyUI Node**
Once the standalone test is successful, you can use Basalt directly inside ComfyUI.

**No manual server startup required:** The ComfyUI node will automatically launch, manage, and shut down the Basalt server in the background based on your execution mode (`subprocess`, `keep_vram`, etc.).
  
**Node Configuration:**
- *script*: Select `basalt_run.py` from the dropdown.
- *server_dir*: Specify the path to your main Basalt folder (the one containing bin/ and serve/).
- *server_python_exe*: (Optional) Specify the path to your Python executable if you are not using ComfyUI's embedded Python. Leave blank to use the default embedded Python.
- *server_engine_bin*: (Optional) Explicitly point to `basalt.exe` if auto-detection fails.

Refer to the `Configurator Parameters (for Basalt engine)`.
Refer to the example in the sections `Models` -> `Qwen4-35B-A3B (for Basalt engine)`.

During inference, you can monitor the server's real-time stats and logs by opening `http://127.0.0.1:8080/` in your browser (assuming the default port is used and not changed in the node's Server Options).

</details>

# Strata Engine: Installation & Configuration Guide

<details>

<summary> Strata Engine: Installation & Configuration Guide</summary>

Strata is a high-performance local inference engine with a **MoE-optimized** backend. Unlike Basalt, which is a single archive with a single model file, the Strata approach is fundamentally different: the model structure is much more complex (dozens of paths, per-model JSON presets, tokenizer references). 

Specifying all of this manually is impractical, so the recommended way is to use the Strata application — it downloads the engine, downloads models, configures everything correctly, and writes a ready-to-use JSON preset per model. In ComfyUI you then only point at two things: the server folder and the model's JSON.

> ⚠️ **CURRENT LIMITATIONS:**
*Video input* is not currently supported.
*Audio input* is not currently supported.
*All model settings* (context size, KV cache type, MoE cache size, GPU split, sampling defaults, etc.) are configured inside the Strata application and stored in the per-model JSON preset. They are not available from the ComfyUI node config - changing them there has no effect. To change a model's behavior, edit/regenerate its JSON in Strata.

**1. Download and Install the Strata Application**
- Go to the official Strata repository/releases page: https://github.com/Niko1221/Strata (check the Releases section for the latest Windows installer/archive).
- Navigate to the **Releases** section and download the latest Windows installer (e.g., `Strata-0.2.35-windows-x64-setup.exe`).
- Install to a permanent location (default: `C:\Users\<user>\AppData\Local\Programs\Strata\control`).
- The control folder must contain a `serve` subdirectory (Python server).

**2. Download Engine & Models Through the App (do NOT do this by hand)**
- Launch the Strata application.
- Inside the app, download the **Strata engine** if it is not already bundled.
- Use the app's **Models** tab to download the models you want (e.g. Qwen4-35B-A3B GSQ / Qwen3.8-Flash-Next IQ3_S). Strata picks the right quantization files, tokenizer, and mmproj automatically.
- For each model, launch it once from the app to verify it loads and generates correctly. This also lets Strata write the correct configuration.
- Strata saves **one JSON preset per model** under: `C:\Users\<user>\AppData\Local\Strata\install\strata-<model-name>.json`.
Do not edit these JSON files by hand unless you know exactly what you are changing — regenerate them from the app instead.

**3. Minimal Setup in ComfyUI**
Once the app has produced a working JSON preset, the ComfyUI node only needs two paths. No manual server startup is required: the node launches, manages, and shuts down the Strata server itself (as an owned subprocess — `python -m serve.server --engine strata --config <your-model>.json`).

**Node configuration:**
- *script*: select `strata_run.py` from the dropdown.
- *model_path*: path to the **model JSON** created by the Strata app for the model you want to run. For example `C:\Users\<user>\AppData\Local\Strata\install\strata-<model-name>.json`
- *server_dir*: path to the Strata **control** folder — the one that contains `serve/`. For example `C:\Users\<user>\AppData\Local\Programs\Strata\control`
- *server_python_exe*: (optional) override the Python interpreter used for `serve.server`. Leave blank to use Strata's embedded Python in `control\python` (or the ComfyUI embedded Python as a fallback).
- *server_port*: (optional) default `8080`; `0` picks a free port. During inference you can open `http://127.0.0.1:<port>/` in a browser to watch the Strata web UI / live stats / logs.

These parameters `max_tokens`, `temperature`, `top_p`, `top_k`, `min_p`, `seed`, `repeat_penalty`, `presence_penalty`, `frequency_penalty`, `stop`, `enable_thinking`, `reasoning_effort`, `reasoning_budget` - are set in the usual way.

Parameters like `n_ctx`, `moe_cache_size`, `split_mode`, `speculative_*`, `moe_*`, etc. are **ignored by the node** and read directly from the model's JSON by the engine. Set them in Strata app.

</details>

# llama-cpp-python Engine: Build Guide

<details>

<summary>llama-cpp-python Engine: Build Guide</summary>

Check the version number of llama-cpp-python from **JamePeng** you're using:
- Version 0.3.17 or latest supports qwen3-VL.
- Version 0.3.30 or latest supports qwen3.5.
- Version 0.3.35 or latest supports gemma4.
- Version 0.4.10 or latest supports Qwen4 and its reasoning-effort template options.

### Variant 1 - Download WHL

<details>

<summary> Download WHL packages for your configuration</summary>

- https://github.com/JamePeng/llama-cpp-python/releases
  
For example:
```
cd *path_to_comfyui*\python_embeded

python -m pip install json_repair,colorama

python -m pip install temp\llama_cpp_python-0.3.18-cp313-cp313-win_amd64.whl
```

> 💡 **WARNING:** These ready-made **basic** VHLs may not have CPU acceleration implementations. Therefore, installing them may not yield any benefit from `n_cpu_moe` or `cpu_moe`. Use VHL with optimizations enabled, or better yet, compile the project yourself for your hardware.

> 💡 **Tip:** In subprocess mode, you can launch it immediately. In other modes, you need to restart Comfy-UI.

</details>

### Variant 2 - Build from source code (I recommend this variant)

<details>

<summary>Installing software before compilation</summary>

1. Check that you have **CUDA Toolkit** installed.
For example: `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0`
- Try installing: https://developer.nvidia.com/cuda-downloads
- Check that the **PATH** in Environment Variables includes the **CUDA Toolkit** bin folder (For example: `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin`).
- After installing CUDA Toolkit, restart your computer.

2. Check that the **NVIDIA Driver** and CUDA Toolkit versions match (the driver can and most often should be newer than the CUDA Toolkit version):
Run command in CMD `nvidia-smi`.

3. Check that you have **Visual C++ Redistributable** installed. 
- Try installing: https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist?view=msvc-170
- Install both versions (x86 and x64).

4. Check that you have **Visual Studio 2022** installed. 
- Install Visual Studio 2022.  
- Install the following packages (they will not be installed by default):
  
☑ Desktop development with C++ (in Workloads tab).

☑ MSVC v143 - VS 2022 C++ x64/x86 build tools (in Individual components tab).

☑ Windows 10/11 SDK (in Individual components tab).

☑ CMake tools for Visual Studio (in Individual components tab).

- The environment variable for MSVC is not added to the **PATH** by default.
Run this command every time in your terminal before compiling:
`call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"`

5. If you use **python_embeded** for Comfy-UI, may need to add missing libs folders: `python_embeded\include`, `python_embeded\libs` (Not Lib\site-packages), `python_embeded\DLLs`:
- From here https://github.com/astral-sh/python-build-standalone/releases download Python **appropriate** version (for example `cpython-3.13.11+20251217-x86_64-pc-windows-msvc-install_only.tar.gz`)
- unzip and copy the necessary folders to `python_embeded`.
   
</details>

<details>

<summary>Build llama-cpp-python from source code</summary>

1. Clone the repositories using Git:
- https://github.com/JamePeng/llama-cpp-python
- https://github.com/ggml-org/llama.cpp
```
git clone https://github.com/JamePeng/llama-cpp-python.git
git clone https://github.com/ggml-org/llama.cpp.git
```
2. Move the second project `llama.cpp\` in the `llama-cpp-python\vendor\` folder

3. Automatically set the paths to MSVC (Windows only):
```
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
```

<details>

<summary>4. Optional: For fast build with Ninja</summary>

Using Ninja enables parallel compilation across CPU cores, significantly reducing build time (but may increase CPU temperature).
Verify Ninja is installed with Visual Studio 2022:

```
ninja --version
1.12.1
```
- Configure environment variables (replace 32 with your desired number of cores):

```
set CMAKE_GENERATOR=Ninja
set MAX_JOBS=16
``` 

</details>

5. Go to the llama-cpp-python folder
```
cd *path_to_src*\llama-cpp-python
```
6. Set CUDA support and install the package: 

```
*path_to_comfyui*\python -m pip install json_repair,colorama

set CMAKE_ARGS=-DGGML_CUDA=on -DCMAKE_CUDA_ARCHITECTURES=120 -DGGML_CUDA_FA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON -DCMAKE_BUILD_TYPE=Release
*path_to_comfyui*\python_embeded\python -m pip install . 
```

✅ The command above is for embedded Python (typical for ComfyUI). Adjust the Python path if you're using a system or virtual environment.

Replace 120 with your сompute сapability number:
```
RTX 50-series (Blackwell) → 120
RTX 40-series → 89
RTX 30-series → 86
RTX 20-series → 75
```

⏱️ Build time: Without Ninja, compilation may take 30–60 minutes depending on your hardware.

⏱️ Build time: With Ninja, compilation may take 1–2 minutes depending on your hardware.

> 💡 **Tip:** In subprocess mode, you can launch it immediately. In other modes, you need to restart Comfu-ui.

</details>

<details>

<summary>Simple bat file for fast rebuild</summary>

The latest (final) main repository + the versions of the llama.cpp that strictly correspond to it:

```bat
cd llama-cpp-python
git pull --rebase
git submodule update --init --recursive --force
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
set CMAKE_GENERATOR=Ninja
set MAX_JOBS=16
set CMAKE_ARGS=-DGGML_CUDA=on -DCMAKE_CUDA_ARCHITECTURES=120 -DGGML_CUDA_FA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON -DCMAKE_BUILD_TYPE=Release
I:\ComfyUI\python_embeded\python.exe -m pip install . --no-cache-dir --no-build-isolation
pause
```

Or the latest (final) main repository + latest (final) llama.cpp:

```bat
cd llama-cpp-python\vendor\llama.cpp\
git pull
cd ..\..\
git pull --rebase
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
set CMAKE_GENERATOR=Ninja
set MAX_JOBS=16
set CMAKE_ARGS=-DGGML_CUDA=on -DCMAKE_CUDA_ARCHITECTURES=120 -DGGML_CUDA_FA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON -DCMAKE_BUILD_TYPE=Release
H:\ComfyUI128\python_embeded\python.exe -m pip install . --no-cache-dir --no-build-isolation
pause
```

✅ The command above is for embedded Python (typical for ComfyUI). Adjust the Python path if you're using a system or virtual environment.

Replace 120 with your сompute сapability number:
```
RTX 50-series (Blackwell) → 120
RTX 40-series → 89
RTX 30-series → 86
RTX 20-series → 75
```

> 💡 **Tip:** In subprocess mode, you can launch it immediately. In other modes, you need to restart Comfu-ui.

</details>

</details>

# CUDA Support

This project requires CUDA runtime libraries. They can be sourced from **CUDA Toolkit**: https://developer.nvidia.com/cuda-downloads

> 💡 **Tip:** After installing **CUDA Toolkit**, restart your computer.

# Installation of ComfyUI_Simple_Qwen3-VL-gguf:
1.Installation to custom_nodes
- Use **ComfyUI Manager** and find **ComfyUI_Simple_Qwen3-VL-gguf**
- OR copy this project to the folder `path_to_comfyui\ComfyUI\custom_nodes`
```
  cd path_to_comfyui\ComfyUI\custom_nodes
  git clone https://github.com/KLL535/ComfyUI_Simple_Qwen3-VL-gguf
```
2. Restart ComfyUI. We check in the console that custom nodes are loading without errors.
3. Restarting the frontend (F5)

# Implementation Features:

The node is split into two parts. All work is isolated in a subprocess. Why? To ensure everything is cleaned up and nothing unnecessary remains in memory after this node runs and llama.cpp. I've often encountered other nodes leaving something behind, and that's unacceptable to me.
> 💡 **Update:** The llama_python_cpp code has been improved and no longer leaks memory, so it is now possible to call llama_cpp directly.

# Nodes

🌐 SQVLM (Core):
- **🌐 LLM Inference (SQVLM)** - A universal Vision-Language model node supporting various GGUF models (Qwen, LLaVA, Gemma, MiniCPM, etc.).
- **🌐 LLM Config (Advanced)** *(NEW)* - The ultimate configuration node. Provides access to all 70+ supported parameters organized into collapsible, logical groups. Features built-in preset management (Save/Rename/Delete) and Windows file browsing.
- **🌐 LLM Prompt Preset** *(NEW)* - Similar to the previous node, it allows you to configure a collection of system prompts.

🛠️ Utils:
- **Master Prompt Loader** - Loads system prompt presets from JSON configuration files. Supports override via an optional string input. Ensures consistency across complex workflows.
- **Simple Style Selector** - Loads user prompt style presets. Can randomly select a style or apply a named preset, appending it to the user prompt for dynamic generation variation.
- **Simple Camera Selector** - Similar to Style Selector, but for camera-related descriptions (lens, lighting, angle). Appends photographic context to the user prompt.
- **Simple Qwen Unload** - Forces unloading of the currently loaded model from VRAM. Essential when using `keep_vram` mode to manually free memory, or to reset the state before loading a new configuration.
- **Simple Remove Think** - Cleans model output by removing `<think>...</think>` sections. Designed for reasoning models (DeepSeek-R1, Qwen-thinking) to return only the final, cleaned response.
- **Simple Trigger Node** - Enforces execution order in complex workflows. Prevents heavy nodes (like `Load Checkpoint`) from executing prematurely and occupying VRAM unnecessarily.
- **Simple Text To Batch** - Splits LLM output by a given separator into a text batch, allowing you to extract multiple scenes or items from a single request.
- **Simple Text Insert** - Inserts text into a specific location defined by a placeholder.
- **Simple Text Replace** - Applies one or multiple rules for auto-replacement or deletion of words/phrases in a single node.
- **Simple Join Strings** - Concatenates up to 10 strings using a specified separator.
- **Ideogram 4 JSON Preview** - Visualizes bounding boxes from Ideogram 4 JSON output directly on the image.
- **Ideogram 4 JSON Swap XY Coordinates** - Fixes coordinate swapping (Y/X) for models like Qwen-9B that stubbornly ignore system instructions, preventing rotated bounding boxes.
- **Fix Batch Images** - Allows you to correctly assemble images into a batch even if some/all images are None.

📸 Video Utils
- **📸 Load Video Fragment** *(NEW)* - Extracts and processes a specific time-coded fragment from a large video file.
- **📸 Simple Gif Maker** *(NEW)* - Creates and saves GIFs with high compression optimization.

⚠️ Deprecated (Legacy):
- **Qwen-VL Vision Language Model** - Legacy version of the main node. Retained *only* for backward compatibility with old workflows. No longer actively developed.
- **LLM Model Config** - Legacy configuration node (Model parameters only).
- **LLM Sampling Config** - Legacy configuration node (Sampling parameters only).

# LLM Inference (SQVLM)
A universal version. The model and its parameters mast be passed to the `config_override` input or described in a file `ComfyUI/user/SimpleQwenVL_configs/system_prompts_user.json`

<img width="546" height="609" alt="image" src="https://github.com/user-attachments/assets/4e06cb5f-4901-4dc3-900d-1324e21806e0" />

<details>

<summary>Modes</summary>

| Mode | Characteristics | Benefits |
|--------|--------|--------|
| subprocess | Inference runs in a separate Python process. The model is loaded and unloaded for each execution. |	✅ Complete isolation – no VRAM leaks. ✅ Safe main script - no crash. 💡 Frees VRAM after each use. |
| direct_clean | Inference runs in the main ComfyUI process. The model is cached between calls, but unloaded immediately after each inference (VRAM freed). Images are transmitted directly (no temporary files).	| ✅ Faster than subprocess (no process spawn overhead). 💡 Still frees VRAM after each use. |
| keep_vram | Inference runs in the main ComfyUI process. The model stays loaded in VRAM after the first inference, and is reused for subsequent calls with the same config hash. |	✅ Maximum speed for batch processing or iterative workflows. 💡 When switching the mode to `direct_clean` or `subprocess`, this cache will be unloaded. | 
| save1-save3 | Allows you to keep the model in VRAM for a long time, if it makes sense. The difference with the `keep_vram` mode is that the model is not cleared after switching modes, and the only way to unload the model is to use the `Simple Qwen Unload` node and unload a specific cache or all caches. A "vacuum cleaner" also clears out all the memory. | ✅ Suitable for storing small models in memory, such as local translators or embedders. 💡 The main thing is to remember unload model manually from VRAM when no longer needed. | 
| direct_clean_batch | ⚠️ EXPERIMENTAL (see description below). Runs in the main process. Accumulates Part A outputs across the queue and flushes them to Part B either on the last queued task or every batch_limit items. Model is unloaded after the final flush. | Huge speedup for "analyze N images → render N results" workflows. The whole queue is processed with a single model load. |
| keep_vram_batch | Same as direct_clean_batch, but the model stays in VRAM after the final flush, ready for the next batch with the same config hash. | Useful when the node's own inputs are also batched, or when you chain multiple batch runs. Requires an explicit Simple Qwen Unload step afterwards to free VRAM. |

<details>

<summary>Batch Modes — How They Work</summary>

Standard mode (e.g. direct_clean):
```
LLM₁ → render₁ → LLM₂ → render₂ → … → LLM₂₀ → render₂₀
```
If an LLM and a rendering model cannot both fit into memory at the same time, they have to be loaded and unloaded repeatedly—which is slow and inefficient.
The core idea is to change the order of processing without making any significant alterations to the workflow.

Batch mode (*_batch):
```
LLM₁ → LLM₂ → … → LLM₂₀   →   render₁ → render₂ → … → render₂₀
      (Part A)                        (Part B)
```
In this mode, 19 renders will be skipped until the 20 LLMs are finished, and all 20 renders will be performed only on the final iteration.
If there is only one task in the queue, the behavior will be no different from the standard one.
If additional tasks are added to the queue while processing is underway, they will automatically be grouped into new batches.
If the queue is cleared, all accumulated tasks will be executed during the final iteration.
The batch size is configured via config_override. It defaults to 20, meaning that after every 20 LLM calls, the process will continue and 20 render operations will be triggered.

However, this setup has 4 drawbacks:
1. You cannot mix different workflows in this mode into a single queue, as the results will become unpredictably intermingled.
2. The queue in ComfyUI will show 19 failed executions.
3. The final execution will take a long time, as it involves processing all the accumulated results at once. It will not be possible to cancel the execution of individual parts - only the entire batch.
4. The previous level of flexibility in configuring workflows is no longer available. For example, if you add 5 tasks to the queue, then change the rendering settings (in Part B) and add another 5 tasks, the original settings for the first 5 tasks will be lost. To avoid this, you must pass the settings through a "pipe" from Part A to Part B; this ensures that each individual task retains its own unique parameters.

Passing data from Part A to Part B
Use the pipe input/output. Whatever you feed into pipe on task i is accumulated together with the text and delivered as a list to Part B. Pack/unpack with Crystools' Pipe to any / Pipe from any — e.g. to carry a unique image per task:
```
LoadImage → Pipe to any → [pipe]  SQVLM  [pipe] → Pipe from any → UseImage
```

⚠️ **Limitations**:
No concurrent workflows. Do not run any other workflow or node in parallel while a *_batch run is in progress — the shared accumulator will mix results.
One batch node per workflow. Using multiple *_batch nodes in the same graph is not supported.

Controls for *_batch modes
| Key | Values | Default | Meaning |
|--------|--------|--------|--------|
| batch_limit | int | 10 | Flush accumulated results every N tasks, even if the queue is not empty. |
| interrupt_mode | str | interrupt | How intermediate tasks are stopped. "interrupt" marks them as "failed" in history. "blocking" uses ExecutionBlocker, but for me, this runs more slowly. |

</details>

</details>

<details>

<summary>Parameters</summary>

### Parameters:
- `image`, `image2`, `image3`... (dynamic added inputs): *IMAGE* - The images to be analyzed. Batch processing is supported.
- `audio`, `audio2`, `audio3`... (dynamic added inputs): *AUDIO* - The audio files to be analyzed (loaded via Load Audio). 💡 Note: The model must support audio (e.g., Gemma4-12B). See the audio_sample_rate parameter.
- `video`, `video2`, `video3`... (dynamic added inputs): *** - VIDEO — The video files to be analyzed (loaded via Load Video) or an image batch (loaded via Load Video 🎥🅥🅗🅢). The video is processed as a reduced set of frames (see the max_frames parameter). 💡 Requires an increased context window (n_ctx). 💡 A large number of frames/files increases context length, which consumes more VRAM; smaller models may lose details. A balance must be struck based on your hardware. 💡 Due to the large file size involved in data transfer, this feature is incompatible with `subprocess` mode.
- `model preset`: *LIST* - Selects a model based on templates defined in `system_prompts_user.json`.
- `system preset`: *LIST* - Selects a system prompt from predefined templates.
- `user prompt`: *STRING*, default: "Describe this image" - The specific prompt for the task, which can include input data and variable placeholders.
- `seed`: *INT*, default: 42
- `unload_all_models`: *BOOLEAN*, default: false - If True, clears the memory before starting.
- `mode`: *LIST*, default: "subprocess" - The operating mode:
`subprocess` — Isolates llama.cpp to prevent memory leaks. The model is completely unloaded from memory after each inference, preventing ComfyUI crashes in case of critical errors.
`direct-clean` — Unloads the model after inference but operates directly, avoiding the overhead of calling a subprocess.
`keep-vram` — Does not unload the model; keeps it in VRAM until another node with a different mode or the Simple Qwen Unload node is executed. This is highly useful for batch processing to avoid unnecessary model loading/unloading when executing consecutive LLM tasks.
`save1, save2, save3` — Auxiliary modes for long-term storage of models in VRAM.
- `config override`: *STRING*, default: None - Overrides specific fields in the model preset template, or defines an entirely new model configuration if model preset is set to None.
- `system prompt override`: *STRING*, default: None - If text is provided here, it will be used as the system prompt, and the **system preset will be ignored**.
- `user_prompt_template`: *STRING*, default: None - Allows you to set a custom user prompt template using {user_prompt} and other placeholders. When provided, automatic placeholder replacement is enabled.
- `variables`: *STRING*, default: None - Allows you to define custom user placeholders enclosed in curly braces {} for use in the system and user prompts. When provided, automatic placeholder replacement is enabled.
- `bypass`: *BOOLEAN*, default: false - If set to True, the node skips processing and passes the `user_prompt` directly to the output `text` without modification.
  
### Output:
- `text`: *STRING* - generated text
- `conditioning`: *CONDITIONING* - For embedding mode only
- `system preset`: *STRING* - Current system prompt (if you want to keep it)
- `user preset`: *STRING* - Current user prompt (if you want to keep it)
- `reasoning`: *STRING* - Reasoning/thinking content (if it was removed by `remove_thinking`)

</details>

# Use Cases: 3 Ways to Configure Your Model

### Method 1: The New Advanced Configurator (Recommended)

The **🌐 LLM Config (Advanced)** node provides a clean, organized interface for all 70+ parameters. 
- Parameters are grouped into collapsible sections (Model, Memory, Sampling, Hardware, etc.), so you only see what you need.
- Windows users can use the "Browse" buttons to select GGUF files from anywhere on the disk.
- Outputs a ready-to-use JSON configuration string to the main node.

### Method 2: Model Preset Dropdown (Best for Workflow Reusability)

Once you have tuned your settings (either via the Advanced Configurator or manually), you can save them as a named preset.
- Use the **Save**, **Rename**, and **Delete** buttons in the Advanced Configurator to manage your library.
- Presets are saved to `system_prompts_user.json` in user folder.
- In the main node (or configurator), simply select your saved preset from the `model_preset` dropdown list. This instantly loads all associated parameters, making it easy to switch between different models without rewiring your workflow.

### Method 3: Manual Text Config (Best for Power Users & Stacking)

<img width="1331" height="696" alt="Image" src="https://github.com/user-attachments/assets/320192ed-d0c2-46bb-bc44-7f24d8348f3a" />

You can bypass the UI widgets entirely and pass configuration directly as a text string.
- `Flexible Formatting:` You don't need perfect JSON. If the `json_repair` library is installed, it will automatically fix missing commas or quotes.
- `Stacking & Overwriting:` Configurations are stackable. Each additional `config_override` input overwrites the specified fields and leaves the rest unchanged. 
- `Use Case:` This is the *only* way to pass brand-new, experimental parameters to the backend script before they are officially added to the Advanced Configurator's UI widgets.

> 💡 Pro Tip: You can combine all three methods! Set a base configuration using a `Preset`, tweak a few settings using the `Advanced Configurator`, and inject a final, specific override (like a custom `stop` sequence) via the `config_override` text input. The system resolves them in that exact order of priority.

# Configurations

Possible model configurations that can be passed to the `config_override` input.

<details>

<summary>Configurator Parameters (for llama_cpp_python)</summary>

📁 Model & Paths

| Field | Type | Default | Description |
|--------|--------|--------|--------|
| model_preset | dropdown | None | Select from saved model presets. Presets are loaded from `system_prompts_user.json` |
| script | string | "qwen3vl_run.py" | Name of Python script to execute. Use "qwen3vl_run.py" for llama_cpp_python engine. |
| model_path | string | "" | Path to GGUF model file. Relative paths are supported. The path is specified relative to `ComfyUI\custom_nodes\ComfyUI_Simple_Qwen3-VL-gguf`. Windows only: Use "Browse Model" button to select from file dialog |
| mmproj_path | string | "" | Path to multimodal projector file (required for vision models). Windows only: Use "Browse MMProj" button |

🗄️ Memory & Context

| Field | Type | Default | Description |
|--------|--------|--------|--------|
| n_ctx | int | 8192 | Context size (max tokens model can process). Rule: `image_tokens + input_tokens + max_tokens ≤ n_ctx`. Increasing this increases VRAM consumption. Too small = truncated responses |
| n_batch | int | 2048 | Batch size for prompt processing. Lower = less VRAM, higher = faster prompt evaluation. Setting `n_batch = n_ctx` can speed up processing |
| n_ubatch | int | 512 | 	Micro-batch size for advanced memory management. Controls physical batch size during inference |
| n_keep | int | 256 | 	Number of tokens to keep in KV-cache from initial prompt. Useful for few-shot/long-context scenarios |
| offload_kqv | bool | True | Offload KV Cache to GPU. Turn OFF to save VRAM (will be slower). Prevents VRAM overflow |
| type_k | dropdown/int | 1=F16 | KV-cache quantization type for Keys. Controls compression/quantization level. 💡 Some variants may not work with all model | 
| type_v | dropdown/int | 1=F16 | KV-cache quantization type for Values. Same as type_k but for Value tensors | 
| load_mode | dropdown/int | -1=AUTO | How llama.cpp loads model weights: `NONE` (buffered direct read into backend buffers — measured fastest with ~50% lower VRAM reserve than MMAP on Windows/Qwen4), `AUTO` (library default), `MMAP` (file-backed, pages on demand; near-instant start but page faults during prefill), `MLOCK`/`MMAP_MLOCK` (lock pages in RAM), `DIRECT_IO`. Replaces the deprecated `use_mmap`/`use_mlock` toggles, which llama-cpp-python ≥0.4.x ignores; legacy keys in presets are translated automatically (`use_mmap → 1=MMAP`, `use_mlock → 2=MLOCK`, both → `3=MMAP_MLOCK`) |
| lazy_mode | dropdown/int | 1=AUTO | Lazy reading of large tensors such as per-layer token embeddings: `ON` reads rows from disk on demand instead of keeping the whole tensor resident in RAM; `AUTO` enables it for tensors over 4 GiB; `OFF` always keeps them resident (fastest steady-state, +RAM) |
| pool_size | int | 4194304 | Memory pool size for llama.cpp. Increase if you get ggml_new_object: not enough space |
| logits_all | bool | False | Evaluate logits for ALL tokens (not just last one). Required for perplexity evaluation, but significantly increases VRAM and time |
| swa_full | bool | False | Enable full Sliding Window Attention context. Required for some models (Mistral/Gemma) to prevent truncation |

🎲 Sampling & Generation
| Field | Type | Default | Description |
|--------|--------|--------|--------|
| max_tokens | int | 2048 | Maximum tokens to generate. Thinking models usually need more (4096+). Smaller = faster but may truncate response |
| temperature | float | 0.7 | Sampling temperature. Lower (0.1) = deterministic/focused, Higher (1.5+) = creative/random. 0.7 is balanced |
| top_p | float | 0.92 | Nucleus sampling cutoff. Model considers tokens whose cumulative probability reaches top_p. Lower = more focused |
| min_p | float | 0.05 | Minimum probability threshold. Tokens with prob < min_p × top_token_prob are filtered out. Great for reducing garbage |
| top_k | int | 0 | Limit to top-K most likely tokens. 0 = disabled. Good for strict output control |
| repeat_penalty | float | 1.1 | Penalty for repeating tokens. Values >1 discourage repetition loops. 1.1 is mild, 1.5+ is aggressive |
| presence_penalty | float | 0.0 | Penalty based on token presence. Positive values encourage new topics, negative favor repetition |
| frequency_penalty | float | 0.0 | Penalty based on token frequency. Positive values reduce repetition of common words |
| words_to_ban | string | "" | Comma-separated list of banned words. Applies logit_bias of -100 to their tokens. Example: woman,Woman,man,Man |

⚙️ Hardware & Acceleration

| Field | Type | Default | Description |
|--------|--------|--------|--------|
| n_gpu_layers | int | -1 | Layers to offload to GPU. -1 = all, 0 = CPU only. Reduce if OOM (try 40→35→30) |
| n_cpu_moe | int | 0 | For MoE models: experts to keep on CPU. Saves VRAM. Slower than full GPU, but faster/stable than OS swap |
| cpu_moe | bool | False | For MoE models: unload ALL experts into RAM. Minimal VRAM usage, slower inference |
| moe_cache_size | int | 0 | ize of the MoE expert cache in MB. 0 = disabled. |
| moe_cache_cpu_share | float | 0.0 | The proportion of MoE cache misses computed on the CPU (0.0–1.0). |
| n_threads | int | 8 | CPU threads for inference. Match physical cores (not hyperthreads) for best performance |
| flash_attn_type | dropdown/int | -1=AUTO | Flash Attention backend. Requires compatible llama.cpp build. AUTO selects best available |
| split_mode | dropdown/int | 0-NONE | GPU splitting: 0=NONE (single GPU), 1=LAYER (distribute layers), 2=ROW (tensor parallelism) |
| main_gpu | int | 0 | Primary GPU index when split_mode=NONE. Works with CUDA_VISIBLE_DEVICES filtering |
| cuda_device | string | "" | Sets CUDA_VISIBLE_DEVICES before init. Single index (0) or comma-separated (0,1). Empty = not set |
| tensor_split | list of strings | "" | Fractions for GPU split (e.g., [0.7, 0.3] for 70%/30%). Only for split_mode=LAYER. Empty = auto-balance |

💬 Chat, Prompts & Variables

| Field | Type | Default | Description |
|--------|--------|--------|--------|
| chat_handler | dropdown/string | "none" | Chat handler for multimodal models: qwen4, gemma4, qwen35, qwen3, qwen25, llava16, minicpmv45, etc. Required for vision models |
| chat_format | dropdown/string | "none" | Chat format for text-only models: llama-2, llama-3, chatml, alpaca, etc. Not needed if chat_handler is set |
| system_prompt_default | string | "" | Default system prompt for the model. Used when no preset or override is provided | 
| system_preset_to_user_prompt | bool | False | Move system preset from system prompt role to user prompt role. Useful for models that follow user prompts better | 
| user_prompt_after_content | bool | True | Insert user_prompt AFTER image/audio/video content. False = insert before |
| enable_variables | bool | False | Enable substitution of {placeholders} in system and user prompts. Auto-vars: {image_num}, {width}, {height}, etc. |
| add_vision_id | dropdown/int | "auto" | Add vision ID token. auto = script decides (True if images ≠ 1 or video > 0). Required for Qwen3/Qwen3.5 |
| add_image_id | string | "" | Template to label images: `\n[Image {num}]:`. {num} = image index. Helps model distinguish multiple images | 
| add_frame_id | string | "" | Template to label video frames: `\n[Frame {num}]:`. Useful for video understanding tasks | 
| add_audio_id | string | "" | Template to label audio files: `\n[Audio {num}]:`. For multi-audio scenarios | 

💭 Thinking & Template Parameters

Everything related to "thinking" has been moved here.

| Field | Type | Default | Description |
|--------|--------|--------|--------|
| enable_thinking | bool | False | Master on/off switch for the model's reasoning pass. Requires more output tokens. When OFF, the template does not open a reasoning block and reasoning_effort is ignored.  |
| reasoning_effort | dropdown | high | Reasoning effort written into the Qwen4 GGUF chat template: `off`, `low`, `high` (template default), `xhigh`. `medium` and `max` are rejected by the template. Ignored when `enable_thinking = false` |
| reasoning_effort_custom | string |  | Custom effort string, overrides reasoning_effort. Use for values not in the dropdown (e.g. 'medium', 'adaptive', 'no_think'). Setting this to 'off'/'none'/'false'/'disabled' is equivalent to "enable_thinking = False |
| remove_thinking | bool | False | Extract <think>...</think> (or reasoning_start/reasoning_end) and <|channel>...<channel|> blocks from the output text and return them as a separate 'reasoning' field. Independent of enable_thinking: works even if the model thinks despite thinking being disabled (some models ignore the toggle). |
| preserve_thinking | bool | True | Template variable `preserve_thinking`. `True` keeps reasoning from earlier assistant turns in the rendered history; `False` keeps it only on and after the last user turn |
| force_reasoning | bool | False | For Qwen3: force reasoning mode even on simple queries. Makes model always "think" before answering |
| reasoning_budget | int | -1 | Hard cap on reasoning tokens (`reasoning_budget`). `-1` = no separate limit, `0` = start the answer immediately. `max_tokens` still limits the whole reply |
| reasoning_start_in_prompt | bool | False | Tells the engine the template already opened `<think>` in the prompt. Set to `True` for the stock Qwen4 template |
| reasoning_budget_message | string | "" | Optional message inserted before `reasoning_end` when the reasoning budget is exhausted |
| reasoning_start_max_tokens | int | 32 | Maximum tokens scanned at the start of generation to find the reasoning_start marker. If the model does not emit it within this many tokens, the reasoning sampler stays inactive and the output is treated as a normal reply. Raise it for models that emit a long preamble before <think>. Ignored when reasoning_budget = -1. |
| reasoning_start | string | `<think>` | Reasoning start marker used for streaming and output splitting |
| reasoning_end | string | `</think>` | Reasoning end marker. The tokenizer keeps it visible across streaming chunks |
| answer_delimiter | string | "" | **[if remove_thinking = true]** Use this for non-standard models to clean up the output. Enter the token where the real answer starts, and the node will automatically cut out all thinking processes and technical tags generated prior to it. |
| reasoning_tokenizer_patch | bool | True | Keep the reasoning_end marker visible when it straddles streaming chunks (patches the llama.cpp tokenizer's detokenize). Cost is negligible (~one int comparison per detokenize call). Disable only if you hit a tokenizer-related bug. |

💬 Prompt Template

| Field | Type | Default | Description |
|--------|--------|--------|--------|
| raw_mode | bool | False | Enable custom raw prompt template mode (bypasses chat handlers). Required for custom templates |
| prompt_template | string | "" | Custom prompt template. Must include {system}, {images}, {user}. |
| stop | list of strings | "" | Stop sequences. JSON list ["</s>", "[INST]"] or comma-separated. Empty = handler default |

🖼️ Multimodal & Media

| Field | Type | Default | Description |
|--------|--------|--------|--------|
| force_mmproj | bool | False | Load mmproj even without media inputs. Preserves template for enable_thinking. Uses VRAM unnecessarily if no media |
| image_min_tokens | int | 0 | Minimum tokens for image embeddings. 0 = not set. Controls memory allocation |
| image_max_tokens | int | 0 | Maximum tokens for image embeddings. 0 = not set. Prevents oversized image encodings |
| max_images | int | 10 | Limit on total incoming images across image/image2/image3 inputs (batch mode can send many) | 
| max_frames | int | 24 | Limit on video frames. More frames = larger context needed. Scaling may lose motion details | 
| max_audios | int | 3 | Limit on incoming audio clips. Batch mode can send multiple audio per input | 
| audio_sample_rate | int | 0 | Target sampling frequency for audio resampling. 0 = not set (keep original) | 
| image_quality | int | 95 | JPEG quality (1-100) when encoding images to data URIs. Higher = better quality, larger size |
| frame_quality | int | 75 | JPEG quality (1-100) when encoding video frames. Lower than images to save space |
| video_mode | dropdown | native | `native` = send the video to llama.cpp (requires ffmpeg and a video-capable model). `images` = extract frames and send them as images |
| video_ffmpeg_bin_dir | string | "" | Directory containing `ffmpeg` and `ffprobe`. Required for `native` video; empty uses PATH. |
| video_fps_target | float | 1.0 | Target frames per second for native video. Lower (0.5-2.0) saves VRAM/context, higher (15-30) captures fast motion. Qwen4 reference uses 1.0 |
| video_timestamp_interval_ms | int | 5000 | Interval between timestamp markers injected into the native video stream. 0 disables timestamps |
| video_no_soundtrack | bool | True | Use video frames only, ignore the audio soundtrack |
| mmproj_batch_max_tokens | int | 1024 | Maximum batch size for the multimodal projector (mmproj). Multimodal tasks require more VRAM per token than standard text, so this value is typically lower than n_batch. Reduce if VRAM is insufficient (to 512 or 256) or increase for faster processing if memory allows |
| image_content_key | string | image_url | Key used for image parts in the chat content array: {'type': KEY, KEY: {...}}. Standard OpenAI-compatible value is 'image_url'. Some handlers expect 'image' instead — set it here if images are ignored. |
| audio_content_key | string | input_audio | Key used for audio parts in the chat content array. Standard OpenAI-compatible value is 'input_audio'. Change only if your handler uses a different key. |
| video_content_key | string | video | Key used for native video parts in the chat content array. No OpenAI standard exists; the llama.cpp generic MTMD handler uses 'video' with a file path as the value.  |

⚡ Speculative Decoding

Speculative decoding accelerates text generation by using a draft model (or statistical n-gram) to predict multiple tokens ahead, which are then verified by the target model in a single batch pass. This can significantly speed up inference when the draft predictions are accurate.

| Field | Type | Default | Description |
|--------|--------|--------|--------|
| speculative_enabled | bool | False | Master switch to enable speculative decoding. |
| speculative_type | int | 3=MTP | Speculative algorithm type. `3=MTP` (Multi-token Prediction, built-in for Qwen3.5/3.8, recommended), `4=DFLASH` (Block-diffusion draft, requires external model), `5=DSPARK` (Markov/confidence heads, requires external model), `7=NGRAM_MAP_K` (Statistical n-gram, no draft model needed, good for code/JSON), `8=NGRAM_MAP_K4V` (N-gram with 4 cached continuations per key). Other types (1,2,6,9,10) are experimental or legacy. |
| draft_n_max | int | 2 | Maximum number of draft tokens to generate per step. `Recommended: 2 for MTP`, `7 for DFlash/DSpark`. Higher values increase potential speedup but reduce acceptance rate. Must be ≤ `n_batch - 1`. |
| draft_p_min | float | 0.0 | Minimum probability threshold to accept a draft token. `0.0` = accept all. For `DFlash/DFlash2`, filters transition probability. For DSpark, filters acceptance confidence. |
| draft_model_path | string | "" | Path to external draft GGUF model. Required for DFlash (4) and DSpark (5). Leave empty for built-in MTP (3) or N-gram (7/8). The draft model vocabulary and embedding dimensions must match the target model. |
| draft_n_gpu_layers | int | -1 | **[External model only]** Number of layers to offload for the external draft model. -1 = 'auto': offload as many layers as fit in VRAM, considering the target model's memory usage (adaptive, safe). -2 = 'all': force-offload every layer to GPU regardless of VRAM pressure (may cause OOM or slowdown on tight memory). 0 = keep all draft layers on CPU. N > 0 = offload exactly N layers. For most cases, -1 is the right choice. Use -2 only if you are sure the draft model fully fits in VRAM and want to eliminate CPU fallback. |
| draft_n_ubatch | int | 0 | Physical micro-batch of the draft model. `0` = inherit the target `n_ubatch`. Qwen4: 128 works in the reference benchmark |
| draft_cpu_moe | bool | False | Keep all draft experts on CPU. Qwen4: keep `False` so the MTP experts stay on GPU |
| draft_n_cpu_moe | int | 0 | Number of draft layers whose experts stay on CPU. `0` = GPU. Qwen4: 0 is recommended |
| draft_backend_sampling | bool | True | **[External model only]** Use backend vocabulary sampler for draft tokens. Recommended `True` for `DFlash v1` and `DSpark` with large vocabularies. `DFlash2` reads its compact selector output directly and ignores this setting. |
| ngram_size_n | int | 8 | **[N-gram only]** Size of the n-gram window (N).** Defines how many previous tokens to match when searching for continuations in the generated text history. |
| ngram_size_m | int | 16 | **[N-gram only]** Maximum length of the draft continuation (M).** How many tokens ahead to propose when a matching n-gram pattern is found. Longer drafts can be faster for highly repetitive output (code, JSON, templates). |
| ngram_min_hits | int | 1 | **[N-gram only]** Minimum number of matching occurrences required to propose a draft.** Higher values increase confidence but reduce the number of proposals. |
| ngram_max_entries_per_key | int | 4 | **[NGRAM_MAP_K4V only]** Maximum cached continuations per n-gram key.** Only used when `speculative_type=8`. Allows caching multiple possible continuations for each n-gram pattern. |
| ctx_checkpoints | int | 0 | Max number of context checkpoints per slot for rollback support. Set to 16 if using N-gram speculative decoding (required for rollbacks when draft is rejected). For standard 1-question-1-answer generation or MTP/DFlash methods, keep at `0` to save VRAM. |
| checkpoint_on_device | bool | False | Store context checkpoints in VRAM (`True`) instead of RAM (`False`). Saves VRAM if `False`, but makes rollbacks slower due to PCIe transfer. Only matters if `ctx_checkpoints > 0` (i.e., only for N-gram). |

🔢 Embeddings & TTS

| Field | Type | Default | Description |
|--------|--------|--------|--------|
| extract_embedding | bool | False | Switch to embedding extraction mode. Uses LlamaEmbedding. Text output replaced by CONDITIONING tensor |
| pooling_type | dropdown/int | 0-NONE | Pooling strategy: -1=UNSPECIFIED (auto), 0=NONE (per-token), 1=MEAN (average), 2=CLS (first token), 3=LAST (last token), 4=RANK (reranking) |
| tokenizer_path | string | "" | Path to external HuggingFace tokenizer. Overrides built-in llama.cpp tokenizer. May slow performance |
| embedding_scale | float | 1.0 | Scalar multiplier for output embedding vector. 1.0 = no scaling. Match magnitude for downstream models |
| convert_emb_to_cond | bool | False | Wrap embedding into ComfyUI CONDITIONING (hidden_states + attention_mask). Required for SD/Flux conditioning |
| extract_tts | bool | False | Switch node to TTS (Text-to-Speech) mode. When enabled, the node generates audio from text instead of user_prompt text. Requires mmproj_path and a TTS-compatible model |
| mmproj_use_gpu | bool | True | Use GPU for mmproj (multimodal projector). Disable for CPU-only inference (slower but works without CUDA) |
| mmproj_flash_attn | bool | True | Enable Flash Attention for mmproj (multimodal projector). Improves performance on supported GPUs. Disable if you encounter compatibility issues |
| language | string | "" | Language code for TTS generation (zh, en, de, it, pt, es, ja, ko, fr, ru). Leave empty for auto-detection or model default. Note: model must support the specified language. |

🛠️ Debug, System & Advanced

| Field | Type | Default | Description |
|--------|--------|--------|--------|
| verbose | bool | False | Enable verbose logging from llama.cpp. Prints detailed inference info to console |
| debug | bool | True | Enable timing output for each stage in console. Shows metrics [DEBUG] inference 80.11 tok/sec 1812 tokens: 22.619s; when llama-cpp-python exposes perf counters the same line ends with the native prefill/eval tok/sec |
| debug_output | bool | False | Print final LLM text output to console | 
| debug_reasoning | bool | False | Print reasoning length, the `</think>` boundary and reasoning tokens to console |
| debug_native_log | bool | False | Raise llama.cpp log verbosity for this inference instead of using `verbose = true` |
| debug_log_filters | string | "" | Comma-separated log filter substrings passed to `llama_cpp._logger.set_log_filters` |
| raw_output | bool | False | Disable output.strip(). Keeps leading/trailing whitespaces in response | 
| streaming_mode | bool | True | Enables token streaming. Allows interrupting generation via the ComfyUI 'Interrupt' button. | 
| clearing_cache | bool | True | Clear cache to prevent execution freezing during heavy memory activity | 
| force_gc_start | bool | False | Force garbage collection after memory clearing (when unload_all_models active). Increases time but cleans memory | 
| force_gc_unload | bool | False | Force garbage collection after deleting LLM model. Prevents memory leake | 
| batch_limit | int | 10 | Batch dispatch mode only (direct_clean_batch / keep_vram_batch). Number of accumulated results to collect before flushing to Part B. Higher = fewer Part B executions, but more RAM held in the accumulator. Flush also happens on the last queued task regardless of this value. | 
| interrupt_mode | dropdown | interrupt | Batch dispatch mode only. How intermediate (accumulating) tasks stop downstream execution: • interrupt — raises InterruptProcessingException; jobs show as interrupted in history. • blocking — uses ExecutionBlocker; cleaner history, but requires ComfyUI ExecutionBlocker support. |  
| script | string | "qwen3vl_run.py" | Name of Python script to execute. Usually don't need to change |
| extra | string | "" | JSON dict of extra keys passed to backend script. For advanced custom parameters |

</details>

<details>

<summary>Configurator Parameters (for Basalt engine)</summary>

📁 Model & Paths

| Field | Type | Default | Description |
|--------|--------|--------|--------|
| model_preset | dropdown | None | Select from saved model presets. Presets are loaded from `system_prompts_user.json` |
| script | string | "qwen3vl_run.py" | Name of Python script to execute. Use "basalt_run.py" for Basalt engine. |
| model_path | string | "" | Path to .basalt model file. Relative paths are supported (relative to custom_nodes dir). |

🗄️ Memory & Context

| Field | Type | Default | Description |
|--------|--------|--------|--------|
| n_ctx | int | 8192 | CLI: --max-context. Maximum context size. Rule: image_tokens + input_tokens + max_tokens ≤ n_ctx. Increasing this increases VRAM consumption. |
| basalt_kv | dropdown | fp16 | CLI: --kv. Basalt-specific KV-cache quantization type: int8, fp8, fp16, nvfp4, q4_0, k8v4, k8v5. |

🎲 Sampling & Generation
| Field | Type | Default | Description |
|--------|--------|--------|--------|
| max_tokens | int | 2048 | Payload: max_tokens. Maximum tokens to generate. Thinking models usually need more (4096+). |
| temperature | float | 0.7 | Payload: temperature. Sampling temperature. Lower (0.1) = deterministic, Higher (1.5+) = creative. |
| top_p | float | 0.92 | Payload: top_p. Nucleus sampling cutoff. Model considers tokens whose cumulative probability reaches this value. |
| min_p | float | 0.05 | Payload: min_p. Minimum probability threshold. Tokens with prob < min_p × top_token_prob are filtered out. |
| top_k | int | 0 | Payload: top_k. Limit to top-K most likely tokens. 0 = disabled. |
| repeat_penalty | float | 1.1 | Payload: repetition_penalty. Penalty for repeating tokens. Values >1 discourage repetition loops. |
| presence_penalty | float | 0.0 | Payload: presence_penalty. Penalty based on token presence. Positive values encourage new topics. |
| frequency_penalty | float | 0.0 | Payload: frequency_penalty. Penalty based on token frequency. Positive values reduce repetition of common words. |

⚙️ Hardware & Acceleration

| Field | Type | Default | Description |
|--------|--------|--------|--------|
| moe_cache_size | int | 0 | CLI: --resident-budget-gib. Size of the MoE expert cache. Specified in MB in UI, automatically converted to GiB for the CLI flag. |
| split_mode | dropdown/int | 0-NONE | CLI: --gpu-mode. GPU splitting mode for multi-GPU setups. 0=NONE (single GPU, flag omitted), 1=LAYER (distributes layers across GPUs, generates --gpu-mode split), 2=ROW (tensor parallelism / peer memory, generates --gpu-mode peer). |
| main_gpu | int | 0 | CLI: --gpu (fallback). Index of the primary GPU (as in nvidia-smi). Used as the target for single-GPU setups or when cuda_device is empty. The primary GPU handles output layers and context routing. |
| cuda_device | string | "" | CLI: --gpu. Explicitly sets the GPU indices for the server. Accepts a single index ("0"), a comma-separated list ("0,1"), or "all". Overrides main_gpu when multiple cards are specified. |
| tensor_split | list of strings | "" | CLI: --gpu-share. VRAM fractions for GPU split (e.g., 0.7, 0.3). Only active when split_mode = 1=LAYER. If the number of fractions doesn't match the GPU count, the parameter is ignored. |
| ram_reserve_mib | int | 2048 | CLI: --ram-reserve-mib. Amount of system RAM to leave free. Critical protection against Windows OOM/swapping. |
| vram_reserve_mib | int | -1 | CLI: --vram-reserve-mib. Amount of VRAM to leave free on the primary GPU for scratch buffers and compute graphs. -1 = Auto |
| stall_seconds | int | 120 | CLI: --stall-seconds. Hang timeout. If the Python server crashes or hangs, the engine will terminate itself to release the GPU. |

💬 Chat, Prompts & Variables

| Field | Type | Default | Description |
|--------|--------|--------|--------|
| system_prompt_default | string | "" | Default system prompt for the model. Used when no preset or override is provided | 
| system_preset_to_user_prompt | bool | False | Move system preset from system prompt role to user prompt role. Useful for models that follow user prompts better | 
| user_prompt_after_content | bool | True | Insert user_prompt AFTER image/audio/video content. False = insert before |
| enable_variables | bool | False | Enable substitution of {placeholders} in system and user prompts. Auto-vars: {image_num}, {width}, {height}, etc. |

💭 Thinking & Template Parameters

Everything related to "thinking" has been moved here.

| Field | Type | Default | Description |
|--------|--------|--------|--------|
| enable_thinking | bool | False | Payload: enable_thinking. Master on/off switch for the model's reasoning pass. Requires more output tokens.  |
| reasoning_effort | dropdown | high | Payload: reasoning_effort. Effort level written into the chat template: off, low, high (default), xhigh. |
| reasoning_effort_custom | string |  | Payload: reasoning_effort. Custom effort string that overrides the dropdown (e.g., medium, adaptive). |
| reasoning_budget | int | -1 | Payload: reasoning_budget. Hard cap on reasoning tokens. -1 = no separate limit, 0 = start the answer immediately. |

💬 Prompt Template

| Field | Type | Default | Description |
|--------|--------|--------|--------|
| stop | list of strings | "" | Payload: stop. Stop sequences. Accepts JSON list ["</s>", "[INST]"] or comma-separated values. Empty = handler default. |

🖼️ Multimodal & Media

| Field | Type | Default | Description |
|--------|--------|--------|--------|
| basalt_vision | list | dynamic | CLI: --vision. Basalt vision mode: dynamic (allocates VRAM per request, recommended), off (rejects images, saves VRAM), cpu (images on the CPU, much slower, no VRAM cost), 0,1,2,3 (sidecar basalt-vision on that GPU). |
| max_images | int | 10 | Limit on total incoming images across image/image2/image3 inputs (batch mode can send many) | 
| image_quality | int | 95 | JPEG quality (1-100) when encoding images to data URIs. Higher = better quality, larger size |
| image_content_key | string | image_url | Key used for image parts in the chat content array: {'type': KEY, KEY: {...}}. Standard OpenAI-compatible value is 'image_url'. Some handlers expect 'image' instead — set it here if images are ignored. |

⚡ Speculative Decoding

| Field | Type | Default | Description |
|--------|--------|--------|--------|
| speculative_enabled | bool | False | Master switch to enable speculative decoding. When False, the script forces --spec 0. When True, it configures the drafter based on speculative_type. |
| speculative_type | int | 3=MTP | Algorithm type. 3=MTP (built-in, no CLI flag sent), 4=DFlash (sends --drafter dflash2), 7/8=N-gram (sends --suffix-draft). |
| draft_n_max | int | 2 | CLI: --spec. Maximum number of draft tokens to generate per step. If 0 the flag is default by Basalt. |
| ngram_size_n | int | 8 | CLI: --suffix-draft. N-gram window size: how many previous tokens to match when searching for continuations. Only active when speculative_type = 7/8. If 0 the flag is default by Basalt. |

🛠️ Debug, System & Advanced

| Field | Type | Default | Description |
|--------|--------|--------|--------|
| verbose | bool | False | CLI: --debug. Enables detailed verbose logging from the Basalt engine to the console. |
| debug | bool | True | Enables timing output for each stage of the script and server lifecycle. |
| debug_output | bool | False | Prints the final LLM text output directly to the console for quick inspection. | 
| streaming_mode | bool | True | Payload: stream. Enables token streaming. | 
| clearing_cache | bool | True | Clear cache to prevent execution freezing during heavy memory activity | 
| force_gc_start | bool | False | Force garbage collection after memory clearing (when unload_all_models active). Increases time but cleans memory | 
| force_gc_unload | bool | False | Force garbage collection after deleting LLM model. Prevents memory leake | 
| batch_limit | int | 10 | Batch dispatch mode only (direct_clean_batch / keep_vram_batch). Number of accumulated results to collect before flushing to Part B. Higher = fewer Part B executions, but more RAM held in the accumulator. Flush also happens on the last queued task regardless of this value. | 
| interrupt_mode | dropdown | interrupt | Batch dispatch mode only. How intermediate (accumulating) tasks stop downstream execution: • interrupt — raises InterruptProcessingException; jobs show as interrupted in history. • blocking — uses ExecutionBlocker; cleaner history, but requires ComfyUI ExecutionBlocker support. |  
| extra | string | "" | JSON dict of extra keys passed to backend script. For advanced custom parameters |

 🌐 Server Options

| Field | Type | Default | Description |
|--------|--------|--------|--------|
| server_dir | string |  | Path to the Basalt folder (must contain `serve` and `bin` subdirectories). Auto-detects from common paths if empty. |
| server_python_exe | string |  | Optional explicit path to the Python interpreter used to launch the Basalt server. Empty = uses current sys.executable. |
| server_engine_bin | string |  | Optional explicit path to basalt.exe. Auto-detects in `<server_dir>/bin/` if empty. |
| server_host | string | 127.0.0.1 | CLI: --host. Bind host for the Basalt server. 127.0.0.1 = local only, 0.0.0.0 = LAN access. |
| server_port | string | 8080 | CLI: --port. Port for the Basalt server. 0 = auto-select a free port (changes on every restart). |
| server_ready_timeout | int | 240 | Seconds to wait for the Basalt server to become ready (model fully loaded) before throwing a timeout error. |
| server_request_timeout | int | 30 | Timeout in seconds for short HTTP requests (`/v1/models`, `/v1/load`, `/v1/unload`). |
| server_chat_timeout | int | 1800 | Timeout in seconds for the `/v1/chat/completions` generation request. Long thinking models may need >1800s. |
| server_unload_strategy | list | kill | Cleanup behavior: kill = `/v1/unload` + terminate server process (full VRAM cleanup), unload = `/v1/unload only`, server stays alive (faster restart). |
| server_extra_args | string |  | Extra arguments manually appended to the Basalt server launch command. Accepts space-separated string or JSON list. |

</details>

<details>

<summary>Configurator Parameters (for Strata engine)</summary>

📁 Model & Paths

| Field | Type | Default | Description |
|--------|--------|--------|--------|
| model_preset | dropdown | None | Select from saved model presets. Presets are loaded from `system_prompts_user.json` |
| script | string | "qwen3vl_run.py" | Name of Python script to execute. **Use "strata_run.py" for Strata engine.** |
| model_path | string | "" | **Path to a Strata model JSON preset.** Must be the `.json` generated by the Strata app — e.g. `C:\Users\<user>\AppData\Local\Strata\install\strata-<model>.json`. Passed to server as `--config`. This is the primary way to select a model. |

🗄️ Memory & Context

All of these are **read by the engine from the model JSON preset**.
Changing them in the node has **no effect**. Edit the JSON (or regenerate it in the Strata app) instead.

🎲 Sampling & Generation
| Field | Type | Default | Description |
|--------|--------|--------|--------|
| max_tokens | int | 2048 | Payload: `max_tokens` / `max_completion_tokens`. Maximum tokens to generate. Thinking models usually need more (4096+). |
| temperature | float | 0.7 | Payload: `temperature`. Sampling temperature. Lower (0.1) = deterministic, higher (1.5+) = creative. |
| top_p | float | 0.92 | Payload: `top_p`. Nucleus sampling cutoff. |
| min_p | float | 0.05 | Payload: `min_p`. Minimum probability threshold. |
| top_k | int | 0 | Payload: `top_k`. Limit to top-K most likely tokens. 0 = disabled. |
| repeat_penalty | float | 1.1 | Payload: `repetition_penalty`. Penalty for repeating tokens. |
| presence_penalty | float | 0.0 | Payload: `presence_penalty`. Penalty based on token presence. |
| frequency_penalty | float | 0.0 | Payload: `frequency_penalty`. Penalty based on token frequency. |

⚙️ Hardware & Acceleration

Read by the engine from the **model JSON preset**. Not available from the node.
Set them in the Strata application (or hand-edit the JSON).

💬 Chat, Prompts & Variables

| Field | Type | Default | Description |
|--------|--------|--------|--------|
| system_prompt_default | string | "" | Default system prompt for the model. Used when no preset or override is provided | 
| system_preset_to_user_prompt | bool | False | Move system preset from system prompt role to user prompt role. Useful for models that follow user prompts better | 
| user_prompt_after_content | bool | True | Insert user_prompt AFTER image content. False = insert before |
| enable_variables | bool | False | Enable substitution of {placeholders} in system and user prompts. Auto-vars: {image_num}, {width}, {height}, etc. |

💭 Thinking & Template Parameters

Everything related to "thinking" has been moved here.

| Field | Type | Default | Description |
|--------|--------|--------|--------|
| enable_thinking | bool | False | Payload: `enable_thinking`. Master on/off switch for the model's reasoning pass. Requires more output tokens.  |
| reasoning_effort | dropdown | high | Payload: `reasoning_effort`. Effort level written into the chat template: `off`, `low`, `high` (default), `xhigh`. |
| reasoning_effort_custom | string |  | Payload: `reasoning_effort`. Custom effort string that overrides the dropdown (e.g., `medium`, `adaptive`). |
| reasoning_budget | int | -1 | Payload: `reasoning_budget`. Hard cap on reasoning tokens. -1 = no separate limit, 0 = start the answer immediately. Only sent when ≥ 0. |

💬 Prompt Template

| Field | Type | Default | Description |
|--------|--------|--------|--------|
| stop | list of strings | "" | Payload: `stop`. Stop sequences. Accepts JSON list `["</s>", "[INST]"]` or comma-separated values. Empty = handler default. |

🖼️ Multimodal & Media

| Field | Type | Default | Description |
|--------|--------|--------|--------|
| max_images | int | 10 | Limit on total incoming images across image/image2/image3 inputs (batch mode can send many) | 
| image_quality | int | 95 | JPEG quality (1-100) when encoding images to data URIs. |
| image_content_key | string | image_url | Key used for image parts in the chat content array: {'type': KEY, KEY: {...}}. Standard OpenAI-compatible value is 'image_url'. Some handlers expect 'image' instead — set it here if images are ignored. |

⚡ Speculative Decoding

All fields are read by the engine from the model JSON. Strata does not pass speculative flags on the CLI.

🛠️ Debug, System & Advanced

| Field | Type | Default | Description |
|--------|--------|--------|--------|
| verbose | bool | False | Forwards Strata server stdout/stderr lines to console. |
| debug | bool | True | Timing output for each stage of the script to console. |
| debug_output | bool | False | Prints the final LLM text output directly to the console for quick inspection. | 
| streaming_mode | bool | True | Payload: `stream`. Enables token streaming. | 
| clearing_cache | bool | True | Clear cache to prevent execution freezing during heavy memory activity | 
| force_gc_start | bool | False | Force garbage collection after memory clearing (when unload_all_models active). Increases time but cleans memory | 
| force_gc_unload | bool | False | Force garbage collection after deleting LLM model. Prevents memory leake | 
| batch_limit | int | 10 | Batch dispatch mode only (direct_clean_batch / keep_vram_batch). Number of accumulated results to collect before flushing to Part B. Higher = fewer Part B executions, but more RAM held in the accumulator. Flush also happens on the last queued task regardless of this value. | 
| interrupt_mode | dropdown | interrupt | Batch dispatch mode only. How intermediate (accumulating) tasks stop downstream execution: • interrupt — raises InterruptProcessingException; jobs show as interrupted in history. • blocking — uses ExecutionBlocker; cleaner history, but requires ComfyUI ExecutionBlocker support. |  
| extra | string | "" | JSON dict of extra keys passed to backend script. For advanced custom parameters |

 🌐 Server Options

| Field | Type | Default | Description |
|--------|--------|--------|--------|
| server_dir | string |  | **Path to the Strata control folder** — must contain `serve/`. Typical: `C:\Users\<user>\AppData\Local\Programs\Strata\control`. Used as `cwd` for the server process. |
| server_python_exe | string |  | Optional explicit path to the Python interpreter used to launch `serve.server`. If empty, tries `<server_dir>/python/python.exe` first, then falls back to `sys.executable` (e.g., ComfyUI's embedded Python). |
| server_host | string | 127.0.0.1 | CLI: `--host`. Bind host for the Strata server. `127.0.0.1` = local only, `0.0.0.0` = LAN access (client will connect via `127.0.0.1`). |
| server_port | string | 8080 | CLI: `--port`. Port for the Strata server. `0` = auto-select a free port (changes on every restart). |
| server_ready_timeout | int | 240 | Seconds to wait for `/health` to return 200 (model fully loaded) before raising a timeout. |
| server_request_timeout | int | 30 | Timeout in seconds for short HTTP requests (`/v1/models`). |
| server_chat_timeout | int | 1800 | Timeout in seconds for `/v1/chat/completions`. Long thinking models may need >1800s. |
| server_unload_strategy | list | kill | Cleanup behavior: `kill` = `POST /unload` + terminate server process (full VRAM cleanup, Windows Job Object kills the whole tree), `unload` = `POST /unload` only, server stays alive (faster restart). |
| server_extra_args | string |  | Extra arguments manually appended to the Strata server launch command. Parsed with `shlex.split`, so quotes work. Appended after `--host`/`--port`. |

</details>

<details>
  
<summary>Qwen4 (detailed settings)</summary>

Qwen4 support is built on `llama-cpp-python >= 0.4.10` and the day-one Qwen4 multimodal release.

- **main GGUF + mmproj** — text, image, and video chat.
- **main GGUF + mmproj + external MTP draft** — the same, plus speculative decoding for faster generation.

The PLE (n-gram embedding) table should already live inside the main GGUF file — either in a single-file model or in a sharded one (e.g. -00002-of-00002). You don't need to load it separately.

To set up, pick chat_handler = "qwen4" and point mmproj_path at the BF16 projector file.

## Recommended parameters for Qwen4

| Existing group | Field | Role for Qwen4 | Recommended value |
|---|---|---|---|
| 📁 Model & Paths | `model_path` | Model first part (`Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`) | 
| 📁 Model & Paths | `mmproj_path` | Vision projector (`mmproj-BF16.gguf`) | 
| 🗄️ Memory & Context | `n_ctx` | Shared by images, sampled frames, history and reply | 20480 |
| 🗄️ Memory & Context | `n_batch` | Prompt processing batch | 256 |
| 🗄️ Memory & Context | `n_ubatch` | Physical micro-batch; the MTP draft inherits it | 128 |
| 🎲 Sampling & Generation | `max_tokens` | Limits the **whole** reply, reasoning included | 8096 |
| 🎲 Sampling & Generation | `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `repetition_penalty` | Thinking Mode | temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0 |
| 🎲 Sampling & Generation | `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `repetition_penalty` | Non-thinking Mode | temperature=0.7, top_p=0.80, top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0 |
| 🎲 Sampling & Generation | `enable_thinking` | Master switch: `false` forces effort `off` | see below |
| 💬 Chat | `chat_handler` | Selects the Qwen4 path | `qwen4` |
| 🖼️ Multimodal | `image_max_tokens` | Image token budget | 384 |
| 🖼️ Multimodal | `video_fps_target` | Native video sampling rate | 1.0 |
| ⚡ Speculative | `speculative_enabled`, `speculative_type`, `draft_model_path`, `draft_n_max`, `draft_n_gpu_layers` | External MTP (`3=MTP`, `mtp-Q8_0.gguf`) | speculative_enabled=on / speculative_type=3 / draft_model_path='mtp-Qwen4-35B-A3B-Q4_K.gguf' / draft_n_max=1 / draft_n_gpu_layers=-2 |

## Reasoning effort and how it interacts with `enable_thinking`

The Qwen4 GGUF chat template accepts **four** effort levels: `off`, `low`, `high` (template default) and `xhigh`.

`enable_thinking` (from the Sampling group) and `reasoning_effort` are combined into one consistent pair before rendering, so the template never sees a conflict:

| `enable_thinking` | `reasoning_effort` | Value sent to the template |
|---|---|---|
| `false` | anything | `enable_thinking`=`false`, `reasoning_effort` as is |
| anything | `off` / `none` / `false` / `disabled` | `enable_thinking`=`false`, `reasoning_effort` as is |
| `true` | `low` / `high` / `xhigh` / custom | `enable_thinking`=`true`, `reasoning_effort` as is |

`reasoning_budget` is a **separate, hard token cap** applied by the engine (`reasoning_budget`), not by the template:

- `-1` — no separate limit (the template effort alone decides how long the model thinks);
- `0` — start the answer immediately;
- `N > 0` — stop reasoning after N tokens and continue with the answer.

`max_tokens` still bounds the entire reply, so a large reasoning budget with a small `max_tokens` will simply truncate the answer. `reasoning_budget_message` is inserted before `reasoning_end` when the budget runs out.

`preserve_thinking` controls: with `true`, reasoning from earlier assistant turns is kept when the history is rendered; with `false`, only the turns on and after the last user message keep their reasoning.

## MTP / speculative decoding with Qwen4

Qwen4 external MTP is enabled with `speculative_enabled = true`, `speculative_type = 3=MTP`, `draft_model_path = mtp-Q8_0.gguf`, `draft_n_max = 1` and `draft_n_gpu_layers = -1`. Unlike the generic rule, **speculative decoding is not disabled for media** on the Qwen4 path — the reference image benchmark runs the projector and the MTP draft together.

The draft controls added for Qwen4 are:

- `draft_n_ubatch` — physical micro-batch of the draft; `0` inherits the target `n_ubatch` (128 in the reference);
- `draft_cpu_moe` / `draft_n_cpu_moe` — keep the draft experts on GPU (both `false` / `0`), which the benchmark shows is faster than moving them to CPU.

## Console debug output

The new debug switches are independent and additive on top of the existing `debug` / `debug_output` / `verbose`:

| Switch | What it prints |
|---|---|
| `debug_reasoning` | `[reasoning] chars=... budget=... end_marker=...` plus a short preview |
| `debug_native_log` | Raises llama.cpp verbosity to DEBUG for the request and restores it afterwards |
| `debug_log_filters` | Comma-separated substrings forwarded to `llama_cpp._logger.set_log_filters` |

`debug_native_log` is preferred over `verbose = true` because it does not dump the whole GGUF metadata and rendered prompt on every run.

## VRAM note

The upstream Qwen4 benchmarks use a 32 GB RTX 5090. On a 24 GB RTX 3090 the Q8_0 main model + BF16 projector + Q8_0 MTP draft may not fit; In this case, try enabling the `cpu_moe` parameter, allocating a cache using the `moe_cache_size` parameter, and using the main model with Q4_K_M quantization.

</details>

## Configuration Files & Presets

<details>
  
<summary>Rules & File Hierarchy</summary>

The system uses a stackable configuration approach. Files are loaded in the following order of priority:

1. `ComfyUI/user/SimpleQwenVL_configs/system_prompts_user.json` *(Recommended)*  
   This is the primary user settings file. It is created automatically on first use. The new `Advanced Configurator` reads from and writes to this file directly via its Save/Rename/Delete buttons. *Edit this file or manage it via the UI.*

2. `system_prompts_user.json` *(Legacy Node Folder)*  
   Located in the node's root directory. Supported for backward compatibility with older setups. If both this file and the `user/` directory file exist, the `user/` directory file takes precedence. Manual editing is discouraged in favor of the UI manager.

3. `system_prompts.json` *(Base Project Settings)*  
   Located in the node's root directory. Contains default, project-level presets maintained by the developer. **Do not edit this file**, as your changes will be overwritten during node updates.

</details>

## User variables input (plaseholders):

<details>
  
<summary>User variables input</summary>

Any placeholders { } can now be specified in the system and user prompts. Their values ​​can be determined through the variables input. Moreover, some of them, if not specified by the user, will be automatically inserted:
{width}, {height}, {image_num}, {ref_num}, {audio_num}, {frame_num}, {user_prompt}

Where:
- `{image_num}` - The total number of images fed to inputs image, image2, image3 at most `max_images` (default 10, see `max_images` config).
- `{frame_num}` - The total number of frames fed to input video at most `max_frames` (default 25, see `max_frames` config).
- `{audio_num}` - The total number of audios fed to input audio at most `max_audios` (default 3, see `max_audios` config).
- `{ref_num}` = {image_num}-1. This is needed for instructions where there is one base image (image input), and the rest are reference images.
- `{user_prompt}` - Text from the user_prompt input
- `{width}` - Length of the first image
- `{height}` - Height of the first image

> 💡 **WARNING:** By default, placeholder replase is disabled for backward compatibility. It can be enabled by:
> - passing user variables to the `variables` input (just like the config input)
> - by using `_user_prompt_template`
> - by forcing it by entering `"enable_variables": true,` in config.

<img width="1199" height="660" alt="Image" src="https://github.com/user-attachments/assets/a5923aa8-3733-4464-9383-60a571dfdf10" />

</details>

# Utils

Description of additional utilities

<details>

<summary>Utils</summary>

## Master Prompt Loader

Allows select a system prompt from templates. In the simplified version of LLM this switch is built in.
<img width="602" height="245" alt="image" src="https://github.com/user-attachments/assets/fbe21fb5-3e9b-4ddc-872f-c722de8190fc" />

<details>

<summary>Parameters</summary>

### Parameters:
- `system prompt opt`: *STRING* - input user text (postfix)
- `system preset`: *LIST* - allows you to select a system prompt from templates

### Output:
- `system prompt`: *STRING* - output = system prompt + input user text, connect to LLM system_prompt input

</details>

## Simple Style Selector/Simple Camera Selector
Allows select a user prompt from templates:
- Styles - replacing an image style, work well.
- Camera settings - instruction to describe the camera, can sometimes give interesting results.

<img width="932" height="240" alt="image" src="https://github.com/user-attachments/assets/53278c09-71f7-4775-a6d1-75c7f909fef1" />

<details>

<summary>Parameters</summary>

### Parameters:
- `user prompt`: *STRING* - input user text (prefix)
- `style/camera preset`: *LIST* - allows you to select a style/camera templates

### Output:
- `user prompt`: *STRING* - output = input user text + style/camera prompt, connect to LLM user_prompt input
- `style/camera name`: *STRING* - preset name (if you want to keep it)

</details>

</details>

# Models (for example):

<img width="2048" height="448" alt="03522-929995336568847" src="https://github.com/user-attachments/assets/0dc6c148-c049-4fc4-9363-eedb04db2785" />

<details>

<summary>Qwen4-35B-A3B (for Strata engine)</summary>

It is better to download the models via the Strata app.

```json
{
  "script": "strata_run.py",
  "model_path": "C:\\Users\\AnY\\AppData\\Local\\Strata\\install\\strata-qwen4-35b-a3b-gsq-rco-iq3_xxs-abliterated.json",
  "max_tokens": 8096,
  "temperature": 1,
  "top_p": 0.95,
  "min_p": 0,
  "top_k": 20,
  "repeat_penalty": 1.05,
  "enable_thinking": true,
  "reasoning_effort": "xhigh",
  "server_dir": "C:\\Users\\AnY\\AppData\\Local\\Programs\\Strata\\control",
  "server_port": 8080
}
```

</details>

<details>

<summary>Qwen4-35B-A3B (for Basalt engine)</summary>

For 24+ GB VRAM
- https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt/tree/main

For 8 GB, 12 GB, 16 GB VRAM
- https://huggingface.co/florian862-art/Qwen4-35B-A3B-STQ-Basalt/tree/main

```json
{
  "script": "basalt_run.py",
  "model_path": "I:/LLM/qwen/Qwen4-35B-A3B-STQ-3.000bpw-16GB.basalt",
  "n_ctx": 20480,
  "max_tokens": 8096,
  "temperature": 1,
  "top_p": 0.95,
  "min_p": 0,
  "top_k": 20,
  "repeat_penalty": 1,
  "enable_thinking": true,
  "reasoning_effort": "xhigh",
  "speculative_enabled": true,
  "draft_n_max": 0,
  "ngram_size_n": 0,
  "server_dir": "H:\\src\\basalt-v0.8.0-windows-x64",
  "server_port": 8080
}
```

</details>

<details>

<summary>Qwen4-35B-A3B (for llama_cpp_python engine)</summary>

- https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF

- https://huggingface.co/OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF

For 16 GiB use `cpu_moe / moe_cache_size / moe_cache_cpu_share` and model `Q4_K_M`

`speculative_enabled: false` — disabled because, when MoE is enabled, performance is faster without it.

```json
{
  "model_path": "I:\\LLM\\qwen\\Qwen4-35B-uncensored\\Qwen4-35B-A3B-Uncensored-Heretic-v3-UD-Q4_K_XL-00001-of-00002.gguf",
  "mmproj_path": "I:\\LLM\\qwen\\Qwen4-35B-uncensored\\mmproj-Qwen4-35B-A3B-BF16.gguf",
  "n_ctx": 20480,
  "n_batch": 256,
  "n_ubatch": 128,
  "type_k": 8,
  "type_v": 8,
  "load_mode": "0=NONE",
  "lazy_mode": "2=ON",
  "max_tokens": 8096,
  "temperature": 1,
  "top_p": 0.95,
  "min_p": 0,
  "top_k": 20,
  "repeat_penalty": 1,
  "cpu_moe": true,
  "moe_cache_size": 9000,
  "moe_cache_cpu_share": 0.3,
  "flash_attn_type": 1,
  "chat_handler": "qwen4",
  "enable_thinking": true,
  "remove_thinking": true,
  "reasoning_start_in_prompt": true,
  "reasoning_tokenizer_patch": true,
  "image_max_tokens": 384,
  "speculative_enabled": false,
  "draft_model_path": "I:\\LLM\\qwen\\Qwen4-35B-uncensored\\mtp-Qwen4-35B-A3B-Q4_K.gguf",
  "draft_n_gpu_layers": -2,
  "draft_n_ubatch": 128
}
```

</details>

<details>

<summary>Flux3 Prompt Enchancer</summary>

- https://huggingface.co/prithivMLmods/flux-3-image-klein-prompt-upsampler-GGUF

```json
{
  "model_path": "I:\\LLM\\flux3\\flux-3-image-klein-pup.Q4_K_M.gguf",
  "mmproj_path": "I:\\LLM\\flux3\\flux-3-image-klein-pup.mmproj-bf16.gguf",
  "max_tokens": 3584,
  "top_p": 0.95,
  "min_p": 0,
  "top_k": 20,
  "repeat_penalty": 1,
  "chat_handler": "generic",
  "force_mmproj": false,
  "video_mode": "native",
  "video_timestamp_interval_ms": 1000,
  "streaming_mode": true
}
```

</details>

<details>

<summary>Qwen3-TTS</summary>

- https://huggingface.co/ggml-org/Qwen3-TTS-12Hz-1.7B-Base-GGUF/tree/main

For example:
`Qwen3-TTS-12Hz-1.7B-Base-bf16.gguf` + `mmproj-Qwen3-TTS-12Hz-1.7B-Base-bf16.gguf`

> 💡 **TIP:** You can provide audio as input, and it will serve as the `speaker_reference`.

```json
{
  "model_path": "I:\\LLM\\tts\\qwen3-tts\\Qwen3-TTS-12Hz-1.7B-Base-bf16.gguf",
  "mmproj_path": "I:\\LLM\\tts\\qwen3-tts\\mmproj-Qwen3-TTS-12Hz-1.7B-Base-bf16.gguf",
  "n_ctx": 4096,
  "max_tokens": 512,
  "temperature": 0.8,
  "top_p": 0.95,
  "top_k": 40,
  "repeat_penalty": 1.05,
  "pooling_type": -1,
  "extract_tts": true,
  "mmproj_batch_max_tokens": 1024,
  "language": "ru"
}
```

</details>

<details>

<summary>Muse-Glimmer-30B</summary>

- https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF

For example (heavily quantized model for 16 GB of VRAM):
`Muse-Glimmer-30B-UD-IQ3_XXS.gguf` + `mmproj-Muse-Glimmer-30B-Q8_0.gguf`

> 💡 **TIP:** specifying type_k and type_v is not required - I need this to save memory

> 💡 **TIP:** Parameters not specified in this list have **default** values. See `Model Configs` sections.

> 💡 **WARNING:** Since prompt_template is used the `enable_thinking` setting will not work. However, you can specify a different parameter `Reasoning strength: low` - which is defined in the `prompt_template`, with the available options being `low`, `medium`, `high`, and `xhigh`. For now, this is the only way to change it - by editing the `prompt_template` string

```json
{
    "model_path": "I:\\LLM\\Muse-Glimmer\\Muse-Glimmer-30B-Heretic-IQ3_XXS.gguf",
    "mmproj_path": "I:\\LLM\\Muse-Glimmer\\mmproj-Muse-Glimmer-30B-Q8_0.gguf",
    "n_batch": 512,
    "type_k": 8,
    "type_v": 8,
    "max_tokens": 4096,
    "temperature": 0.1,
    "top_p": 0.95,
    "top_k": 64,
    "remove_thinking": true,
    "answer_delimiter": "<|start|>assistant to=user<|message|>",
    "chat_handler": "generic",
    "raw_mode": true,
    "prompt_template": "<|start|>system<|message|>{system}\\n\\nReasoning strength: low.\\n\\n# Valid recipients: \"self\", \"user\".<|eot|><|start|>user<|message|>{images}{user}<|eot|><|start|>assistant",
    "stop": "<|end_of_text|>, <|eot|>",
    "force_mmproj": false,
    "streaming_mode": true
}
```

</details>

<details>

<summary>Qwen3.8-27B</summary>

- https://huggingface.co/Blackfrost-AI/Qwen3.8-27B-ABLITERATED-GGUF

For example (for 16 Gb VRAM):
`Qwen3.8-27B-ABLITERATED-Q3_K_S.gguf` + `mmproj-BF16.gguf`

> 💡 **TIP:** Parameters not specified in this list have **default** values. See `Model Configs` sections.

```json
{
    "model_path": "I:\\LLM\\qwen\\Qwen3.8-27B\\Qwen3.8-27B-ABLITERATED-Q3_K_S.gguf",
    "mmproj_path": "I:\\LLM\\qwen\\Qwen3.8-27B\\mmproj-BF16.gguf",
    "n_batch": 4096,
    "top_p": 0.8,
    "top_k": 20,
    "repeat_penalty": 1.05,
    "chat_handler": "qwen35",
    "image_min_tokens": 1024,
    "image_max_tokens": 2048
}
```

</details>

<details>

<summary>Ernie Image Prompt Enhancer</summary>

Highly specialized LLM for Ernie Image. 

- https://huggingface.co/Green-Sky/Ernie-Image-Prompt-Enhancer-Ministral-3B-GGUF

- https://huggingface.co/unsloth/Ministral-3-3B-Reasoning-2512-GGUF

For example: `Ernie-Image-Prompt-Enhancer-Ministral-3.8B-Q4_K_M.gguf` + `mmproj-BF16.gguf`

> 💡 **TIP:** A special `system prompt` is required; in the templates it is called `Ernie Prompt Enhancer`.

> 💡 **TIP:** The `user prompt` should look like this: `{"prompt": "{prompt}", "width": {width}, "height": {height}}`

> 💡 **TIP:** `mmproj` should be left empty "" if image input are not needed.

> 💡 **TIP:** The result will only be in Chinese.

```json
{
    "model_path": "H:\\LLM3\\ernie\\Ernie-Image-Prompt-Enhancer-Ministral-3.8B-Q4_K_M.gguf",
    "mmproj_path": "H:\\LLM3\\ernie\\mmproj-BF16.gguf",
    "n_ctx": 4096,
    "temperature": 0.8,
    "top_p": 0.8,
    "top_k": 64,
    "repeat_penalty": 1.05,
    "chat_handler": "llava15",
    "raw_mode": true,
    "prompt_template": "[SYSTEM_PROMPT]{system}[/SYSTEM_PROMPT][INST]{user}{images}[/INST]",
    "stop": "[\"</s>\",\"[INST]\",\"[/INST]\"]",
    "image_min_tokens": 1024,
    "image_max_tokens": 1024
}
```

</details>

<details>

<summary>gemma-4-12B</summary>

- https://huggingface.co/lmstudio-community/gemma-4-12B-it-QAT-GGUF

```json
{
    "model_path": "I:\\LLM\\gemma\\gemma-4-12B-it-QAT-GGUF\\gemma-4-12B-it-qat-uncensored-heretic-UDmerge-Q4_K_XXL.gguf",
    "mmproj_path": "I:\\LLM\\gemma\\gemma-4-12B-it-QAT-GGUF\\mmproj-gemma-4-12B-it-QAT-BF16.gguf",
    "n_ctx": 12288,
    "max_tokens": 10240,
    "temperature": 0.5,
    "top_p": 0.9,
    "top_k": 20,
    "repeat_penalty": 1.05,
    "chat_handler": "gemma4",
    "enable_thinking": true
}
```

For Audio/Video:
```json
{
    "model_path": "I:\\LLM\\gemma\\gemma-4-12B-it-QAT-GGUF\\gemma-4-12B-it-qat-uncensored-heretic-UDmerge-Q4_K_XXL.gguf",
    "mmproj_path": "I:\\LLM\\gemma\\gemma-4-12B-it-QAT-GGUF\\mmproj-gemma-4-12B-it-QAT-BF16.gguf",
    "n_ctx": 80384,
    "n_batch": 512,
    "max_tokens": 10240,
    "temperature": 0.5,
    "top_p": 0.9,
    "top_k": 20,
    "repeat_penalty": 1.05,
    "chat_handler": "gemma4",
    "enable_thinking": true,
    "max_frames": 120,
    "audio_sample_rate": 16000
}
```

</details>

<details>

<summary>HY-MT2 (translate)</summary>

- https://huggingface.co/tencent/Hy-MT2-1.8B-GGUF

For example: `Hy-MT2-1.8B-Q4_K_M.gguf`

> 💡 **TIP:** Here I made a prompt template in which the target_language is set through the `system_prompt_override` input. Just supply the text with the target language there, for example `Russian`. And the text that needs to be translated should be submitted to the `user_prompt` input.

> 💡 **WARNING:** The model is highly specialized and understands only strictly defined tasks.

```json
{
    "model_path": "H:\\LLM3\\Hy-MT2-1.8B-Q4_K_M.gguf",
    "n_ctx": 4096,
    "n_batch": 4096,
    "use_mmap": true,
    "top_p": 0.6,
    "top_k": 20,
    "repeat_penalty": 1.05,
    "system_prompt_default": "Russian",
    "raw_mode": true,
    "prompt_template": "<｜hy_begin▁of▁sentence｜>Translate the following segment into {system}, without additional explanation.<｜hy_place▁holder▁no▁3｜><｜hy_User｜>{user}<｜hy_Assistant｜>",
    "stop": "[\"<｜hy_place▁holder▁no▁2｜>\"]"
}
```

- https://huggingface.co/tencent/Hy-MT2-7B-GGUF

For example: `Hy-MT2-7B-Q4_K_M.gguf`

```
{
    "model_path": "H:\\LLM3\\Hy-MT2-7B-Q4_K_M.gguf",
    "n_ctx": 4096,
    "n_batch": 4096,
    "use_mmap": true,
    "top_p": 0.6,
    "top_k": 20,
    "repeat_penalty": 1.05,
    "system_prompt_default": "Russian",
    "raw_mode": true,
    "prompt_template": "<|startoftext|>Translate the following segment into {system}, without additional explanation.<|extra_4|>{user}<|extra_0|>",
    "stop": "[\"<|eos|>\"]"
}
```

- https://huggingface.co/mradermacher/Hy-MT2-30B-A3B-GGUF

For example: `Hy-MT2-30B-A3B.Q4_K_M.gguf`

> 💡 **TIP:** "n_cpu_moe": 12 to 16G VRAM

```
{
    "model_path": "H:\\LLM3\\Hy-MT2-30B-A3B-Q4_K_M.gguf",
    "n_ctx": 4096,
    "n_batch": 4096,
    "temperature": 0.3,
    "top_p": 0.6,
    "top_k": 20,
    "repeat_penalty": 1.05,
    "n_cpu_moe": 12,
    "system_prompt_default": "Russian",
    "raw_mode": true,
    "prompt_template": "<|start_header_id|>user<|end_header_id|>\\n\\nTranslate the following segment into {system}, without additional explanation.\\n\\n{user}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\\n\\n",
    "stop": "[\"<|eot_id|>\",\"<|start_header_id|>\"]"
}
```

</details>

<details>

<summary>Qwen3.6-35B-A3B</summary>

- https://lmstudio.ai/models/qwen/qwen3.6-35b-a3b

For example:
`Qwen3.6-35B-A3B-Q4_K_M.gguf` + `mmproj-Qwen3.6-35B-A3B-BF16.gguf`

> 💡 **Tip:** Q4_K_M is already quite an old quantization. Search for models on huggingface and choose models with better quantization, such as UD_IQ from unsloth. They will be smarter and lighter.

- https://huggingface.co/mudler/Qwen3.6-35B-A3B-APEX-GGUF

For example:
`Qwen3.6-35B-A3B-APEX-I-Quality.gguf` + `mmproj.gguf`

- https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF

For example:
`Qwen3.6-35B-A3B-UD-IQ4_XS.gguf` + `mmproj-BF16.gguf`

> 💡 **Tip:** If there is a BF16 version for mmproj, choose it, it is better than F16.


Examples:

This model not fit in 16 Gb VRAM.
Settings for `n_cpu_moe` offloading:

> 💡 **Tip:** `use_mmap = false` - Provides better speed, but the model may take longer to load, it needs to be tested.

> 💡 **Tip:** `split_mode = 0` - Provides better speed on a single GPU, eliminating performance drops after launch.

```json
{
    "model_path": "H:\\LLM\\lmstudio-community\\Qwen3.6-35B-A3B-GGUF\\Qwen3.6-35B-A3B-Q4_K_M.gguf",
    "mmproj_path": "H:\\LLM\\lmstudio-community\\Qwen3.6-35B-A3B-GGUF\\mmproj-Qwen3.6-35B-A3B-BF16.gguf",
    "use_mmap": true,
    "max_tokens": 4096,
    "temperature": 0.8,
    "top_p": 0.95,
    "top_k": 40,
    "n_cpu_moe": 20,
    "chat_handler": "qwen35",
    "enable_thinking": true,
    "image_min_tokens": 1024,
    "image_max_tokens": 2048
}
```

```json
{
    "model_path": "H:\\LLM2\\qwen\\Qwen3.6-35B-A3B-UD\\Qwen3.6-35B-A3B-UD-IQ4_XS.gguf",
    "mmproj_path": "H:\\LLM2\\qwen\\Qwen3.6-35B-A3B-UD\\mmproj-BF16.gguf",
    "use_mmap": true,
    "max_tokens": 4096,
    "temperature": 0.8,
    "top_p": 0.95,
    "top_k": 40,
    "n_cpu_moe": 16,
    "chat_handler": "qwen35",
    "enable_thinking": true,
    "image_min_tokens": 1024,
    "image_max_tokens": 2048
}
```

```json
{
    "model_path": "H:\\LLM2\\qwen\\Qwen3.6-35B-A3B-APEX\\Qwen3.6-35B-A3B-APEX-I-Quality.gguf",
    "mmproj_path": "H:\\LLM2\\qwen\\Qwen3.6-35B-A3B-APEX\\mmproj.gguf",
    "use_mmap": true,
    "max_tokens": 4096,
    "temperature": 0.8,
    "top_p": 0.95,
    "top_k": 40,
    "n_cpu_moe": 20,
    "chat_handler": "qwen35",
    "enable_thinking": true,
    "image_min_tokens": 1024,
    "image_max_tokens": 2048
}
```

</details>

<details>

<summary>Qwen3.6-27B</summary>

- https://huggingface.co/unsloth/Qwen3.6-27B-GGUF

For example:
`Qwen3.6-27B-UD-IQ3_XXS.gguf` + `mmproj-BF16.gguf`

Fit in 16 Gb VRAM:

```json
{
    "model_path": "H:\\LLM\\lmstudio-community\\Qwen3.6-27B-GGUF\\Qwen3.6-27B-UD-IQ3_XXS.gguf",
    "mmproj_path": "H:\\LLM\\lmstudio-community\\Qwen3.6-27B-GGUF\\mmproj-BF16.gguf",
    "top_p": 0.95,
    "top_k": 40,
    "chat_handler": "qwen35",
    "enable_thinking": true,
    "image_min_tokens": 1024,
    "image_max_tokens": 2048
}
```

</details>

<details>

<summary>Nemotron-3-Nano-Omni-30B</summary>

- https://huggingface.co/unsloth/NVIDIA-Nemotron-3-Nano-Omni-30B-A3B-Reasoning-GGUF

For example:
`NVIDIA-Nemotron-3-Nano-Omni-30B-A3B-Reasoning-UD-IQ4_NL.gguf` + `mmproj-BF16.gguf`

Not fit in 16 Gb VRAM -> Use `n_cpu_moe = 24`:

```json
{
    "model_path": "H:\\LLM2\\nemotron\\NVIDIA-Nemotron-3-Nano-Omni-30B\\NVIDIA-Nemotron-3-Nano-Omni-30B-A3B-Reasoning-UD-IQ4_NL.gguf",
    "mmproj_path": "H:\\LLM2\\nemotron\\NVIDIA-Nemotron-3-Nano-Omni-30B\\mmproj-BF16.gguf",
    "n_batch": 8192,
    "max_tokens": 4096,
    "temperature": 0.6,
    "top_p": 0.95,
    "top_k": 40,
    "n_cpu_moe": 24,
    "chat_handler": "qwen35",
    "enable_thinking": true
}
```

> 💡 **WARNING:** Chat handler `qwen35` is not compatible with this model. The model will work, but the quality may deteriorate.

There is an alternative solution: override the chat template.
If you only need to process text and/or images, you can use this template overrides:
Thinking version (add these lines):

```json
    "chat_handler": "llava15",
    "raw_mode": true,
    "prompt_template": "<|im_start|>system\\n{system}<|im_end|>\\n<|im_start|>user\\n{images}{user}<|im_end|>\\n<|im_start|>assistant\\n<think>\\n",
    "stop": "<|endoftext|>"
```

Non-thinking version (add these lines):

```json
    "chat_handler": "llava15",
    "raw_mode": true,
    "prompt_template": "<|im_start|>system\\n{system}<|im_end|>\\n<|im_start|>user\\n{images}{user}<|im_end|>\\n<|im_start|>assistant\\n",
    "stop": "<|endoftext|>"
```

</details>

<details>

<summary>Gemma4-26B-A4B</summary>

- https://huggingface.co/noctrex/gemma-4-26B-A4B-it-uncensored-heretic-MXFP4_MOE-GGUF

For example:
`Huihui-gemma-4-26B-A4B-it-abliterated-MXFP4_MOE.gguf` + `mmproj-BF16.gguf`

Not fit in 16 Gb VRAM -> set `n_cpu_moe`.

```json
{
    "model_path": "H:\\LLM2\\gemma\\Huihui-gemma-4-26B-A4B-it-abliterated-MXFP4_MOE\\Huihui-gemma-4-26B-A4B-it-abliterated-MXFP4_MOE.gguf",
    "mmproj_path": "H:\\LLM2\\gemma\\Huihui-gemma-4-26B-A4B-it-abliterated-MXFP4_MOE\\mmproj-BF16.gguf",
    "n_ctx": 4096,
    "n_batch": 512,
    "max_tokens": 4096,
    "top_p": 0.95,
    "top_k": 40,
    "n_cpu_moe": 10,
    "chat_handler": "gemma4"
}
```

</details>

<details>

<summary>Gemma4-E4B</summary>

- https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF
- https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF
- https://huggingface.co/HauhauCS/Gemma-4-E4B-Uncensored-HauhauCS-Aggressive

For example:
`gemma-4-E4B-it-IQ4_XS.gguf` + `mmproj-BF16.gguf`

Option appeared `enable_thinking": false`, but he doesn't turn off thinking :).

```json
{
    "model_path": "H:\\LLM2\\gemma4\\gemma-4-E4B-it-IQ4_XS.gguf",
    "mmproj_path": "H:\\LLM2\\gemma4\\mmproj-BF16.gguf",
    "n_ubatch": 2048,
    "temperature": 1.0,
    "top_p": 0.95,
    "min_p": 0.01,
    "top_k": 64,
    "repeat_penalty": 1.0,
    "chat_handler": "gemma4"
}
```

You can write custom `prompt template` and then thinking will turn off.

```json
{
    "model_path": "H:\\LLM2\\gemma4\\gemma-4-E4B-it-IQ4_XS.gguf",
    "mmproj_path": "H:\\LLM2\\gemma4\\mmproj-BF16.gguf",
    "n_ubatch": 2048,
    "temperature": 1.0,
    "top_p": 0.95,
    "min_p": 0.01,
    "top_k": 64,
    "repeat_penalty": 1.0,
    "chat_handler": "gemma4",
    "raw_mode": true,
    "prompt_template": "<|turn>system\n{system}<turn|>\n<|turn>user\n{images}\n{user}<turn|>\n<|turn>model\n",
    "stop": "[\"<turn|>\",\"<eos>\",\"<|end_of_turn|>\"]"
}
```

</details>

<details>

<summary>Sulphur prompt enhancer</summary>

An interesting uncensored fine-tuned model for LTX 2.3.

- https://huggingface.co/SulphurAI/Sulphur-2-base/tree/main/prompt_enhancer

> 💡 **Warning:** A highly specialized model for enhance prompts for LTX 2.3.

> 💡 **Warning:** The module is poorly described, so the following settings are set by eye. More optimal settings may exist.

> 💡 **Tip:** `system_preset_to_user_prompt: true` means that the system prompt will be passed to the user prompt (before user prompt). 

> 💡 **Tip:** `user_prompt_after_content: false` means that the image will be transmitted at the end.

system_prompt: `none` or `LTX I2V` or `LTX T2V` or `enhance this for video generation`

```json
{
    "model_path": "H:\\LLM2\\sulphur\\sulphur_prompt_enhancer_model-q8_0.gguf",
    "mmproj_path": "H:\\LLM2\\sulphur\\mmproj-BF16.gguf",
    "n_batch": 4096,
    "use_mmap": true,
    "temperature": 0.8,
    "top_p": 0.9,
    "top_k": 40,
    "chat_handler": "qwen35",
    "system_preset_to_user_prompt": true,
    "user_prompt_after_content": false,
    "force_mmproj": false,
    "image_min_tokens": 1024,
    "image_max_tokens": 2048
}
```

</details>

<details>

<summary>Cydonia-24B</summary>

An interesting fine-tuned model based on mistral.

- https://huggingface.co/mradermacher/Cydonia-24B-v4.3-absolute-heresy-GGUF

There is no visual encoder (mmproj) here, but you can take it from the base model (Mistral-Small), for example from here:

- https://huggingface.co/ggml-org/Mistral-Small-3.1-24B-Instruct-2503-GGUF/tree/main

> 💡 **Warning:** This is diffefent `mmproj` projector! If the projector didn't freeze during fine-tune, it may have degraded (the vector space "floated"). In this case, there is a 95% chance that the projector is not damaged.

For example:
`Cydonia-24B-v4.3-absolute-heresy.IQ4_XS.gguf` + `mmproj-Mistral-Small-3.1-24B-Instruct-2503-f16.gguf`

> 💡 **Warning:** I couldn't find a compatible chat handler, so I'm using a custom one. 

```json
{
    "model_path": "H:\\LLM2\\Cydonia_24b\\Cydonia-24B-v4.3-absolute-heresy.IQ4_XS.gguf",
    "mmproj_path": "H:\\LLM2\\Cydonia_24b\\mmproj-Mistral-Small-3.1-24B-Instruct-2503-f16.gguf",
    "top_p": 0.9,
    "min_p": 0.02,
    "top_k": 40,
    "chat_handler": "llava15",
    "raw_mode": true,
    "prompt_template": "[SYSTEM_PROMPT]{system}[/SYSTEM_PROMPT][INST]{images}{user}[/INST]",
    "stop": "[\"</s>\",\"[INST]\",\"[SYSTEM_PROMPT]\"]"
}
```

</details>


<details>

<summary>Qwen3.5-9B</summary>

- https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF
- https://huggingface.co/unsloth/Qwen3.5-2B-GGUF
- https://huggingface.co/unsloth/Qwen3.5-4B-GGUF
- https://huggingface.co/unsloth/Qwen3.5-9B-GGUF

For example:
`Qwen3.5-9B-Q4_K_M.gguf` + `mmproj-BF16.gguf`

And a new option appeared `enable_thinking": true`, - If you want the model to think (this may give a better result), write true, but this will take more time and require more context, plus the `think` section will have to be cut off later.

Other parameters should be selected based on recommendations, based on the task, or empirically, as you prefer.

```json
{
    "model_path": "I:\\LLM\\qwen\\qwen35-9b\\Qwen3.5-9B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf",
    "mmproj_path": "I:\\LLM\\qwen\\qwen35-9b\\mmproj-Qwen3.5-9B-Uncensored-HauhauCS-Aggressive-BF16.gguf",
    "temperature": 0.5,
    "top_p": 0.8,
    "top_k": 20,
    "repeat_penalty": 1.0,
    "chat_handler": "qwen35",
    "image_min_tokens": 1024,
    "image_max_tokens": 2048
}
```

</details>

<details>

<summary>Qwen3-VL-8B</summary>

- https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF/tree/main
- https://huggingface.co/mradermacher/Qwen3-VL-8B-Instruct-abliterated-v2.0-GGUF

For example:
`Qwen3-VL-8B-Instruct-abliterated-v2.0.Q8_0.gguf` + `Qwen3-VL-8B-Instruct-abliterated-v2.0.mmproj-Q8_0.gguf`

```json
{
    "model_path": "H:\\LLM2\\Qwen3-VL-8B-Instruct-abliterated-v2.0.Q8_0.gguf",
    "mmproj_path": "H:\\LLM2\\Qwen3-VL-8B-Instruct-abliterated-v2.0.mmproj-Q8_0.gguf",
    "min_p": 0.01,
    "top_k": 40,
    "chat_handler": "qwen3",
    "image_min_tokens": 1024,
    "image_max_tokens": 2048
}
```

</details>

<details>

<summary>Gemma3-12B</summary>

- https://huggingface.co/unsloth/gemma-3-12b-it-GGUF
  
For example: `gemma-3-12b-it-Q4_K_M.gguf` + `mmproj-BF16.gguf`

```json
{
    "model_path": "H:\\LLM2\\gemma3_12b\\gemma-3-12b-it-Q4_K_M.gguf",
    "mmproj_path": "H:\\LLM2\\gemma3_12b\\mmproj-BF16.gguf",
    "n_batch": 4096,
    "top_p": 0.95,
    "min_p": 0.01,
    "repeat_penalty": 1.0,
    "chat_handler": "gemma3",
    "image_min_tokens": 256,
    "image_max_tokens": 256
}
```

</details>

<details>

<summary>Joycaption-Beta</summary>

- https://huggingface.co/concedo/llama-joycaption-beta-one-hf-llava-mmproj-gguf/tree/main

For example:
`llama-joycaption-beta-one-hf-llava-q8_0.gguf` + `llama-joycaption-beta-one-llava-mmproj-model-f16.gguf`

> 💡 **Tip:** This model likes it when the task is written in `user_prompt`, so we use the option `"system_preset_to_user_prompt": true`. The system prompt is always the same `"system_prompt_default": "You are a helpful image captioner."` - set this text as the default value. The model requires a special prompt template. So, enable `"raw_mode": true`. This will set the new `prompt_template` and `stop` words for this model. With these parameters, the model will stop sticking, communicating with itself (with the assistant) and will strictly follow the prompt.

```json
{
    "model_path": "H:\\LLM2\\joycaption-beta\\llama-joycaption-beta-one-hf-llava-q8_0.gguf",
    "mmproj_path": "H:\\LLM2\\joycaption-beta\\llama-joycaption-beta-one-llava-mmproj-model-f16.gguf",
    "n_ctx": 2048,
    "n_batch": 1024,
    "max_tokens": 512,
    "temperature": 0.6,
    "top_p": 0.9,
    "min_p": 0.01,
    "top_k": 40,
    "repeat_penalty": 1.2,
    "chat_handler": "llava15",
    "system_prompt_default": "You are a helpful image captioner.",
    "system_preset_to_user_prompt": true,
    "raw_mode": true,
    "prompt_template": "<|start_header_id|>system<|end_header_id|>\n\n{system}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{images}{user}<|eot_id|><|start_header_id|>assistant<|end_header_id|>",
    "stop": "[\"<|eot_id|>\",\"<|end_of_text|>\"]"
}
```

</details>

<details>

<summary>Ministral-3-14B</summary>

- https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512-GGUF/tree/main

For example:
`Ministral-3-14B-Instruct-2512-Q4_K_M.gguf` + `Ministral-3-14B-Instruct-2512-BF16-mmproj.gguf`

```json
{
    "model_path": "H:\\LLM2\\Ministral-3-14B-Instruct-2512-Q4_K_M.gguf",
    "mmproj_path": "H:\\LLM2\\Ministral-3-14B-Instruct-2512-BF16-mmproj.gguf",
    "temperature": 0.3,
    "min_p": 0.01,
    "top_k": 40,
    "chat_handler": "llava15",
    "raw_mode": true,
    "prompt_template": "[INST]{system}\\n\\n{images}{user}[/INST]",
    "stop": "[\"</s>\",\"[INST]\",\"[/INST]\"]",
    "image_min_tokens": 1024,
    "image_max_tokens": 1024
}
```

</details>

<details>

<summary>Mistral-Nemo-Instruct-2407-Q8(text)</summary>

- https://huggingface.co/bartowski/Mistral-Nemo-Instruct-2407-GGUF

For example: `Mistral-Nemo-Instruct-2407-Q8_0.gguf`

```json
{
    "model_path": "H:\\LLM2\\Mistral-Nemo-Instruct-2407-Q8_0.gguf",
    "max_tokens": 1536,
    "temperature": 0.3,
    "min_p": 0.01,
    "top_k": 40,
    "chat_format": "mistral-instruct",
    "force_mmproj": false
}
```

</details>

<details>

<summary>Qwen3-4b-Z-Engineer-V2(text)</summary>

- https://huggingface.co/BennyDaBall/qwen3-4b-Z-Image-Engineer
  
For example: `Qwen3-4b-Z-Engineer-V2.gguf`

```json
{
    "model_path": "I:\\LLM\\qwen\\Qwen3-4b-Z-Engineer-V2.gguf",
    "n_ctx": 4096,
    "min_p": 0.01,
    "chat_format": "qwen",
    "force_mmproj": false
}
```

</details>

<details>

<summary>BGE-M3-Q4_K_M (encoder)</summary>

A fast encoder that allows you to obtain text embeddings that can then be used for searching in vector databases.

- https://huggingface.co/groonga/bge-m3-Q4_K_M-GGUF
  
For example: `bge-m3-q4_k_m.gguf`

```json
{
    "model_path": "I:\\LLM\\encoder\\bge\\bge-m3-q4_k_m.gguf",
    "n_ctx": 2048,
    "force_mmproj": false,
    "extract_embedding": true,
    "pooling_type": 1
}
```

</details>

<details>

<summary>Z-Qwen_3_4b-Q8_0 (encoder)</summary>

- https://huggingface.co/Qwen/Qwen3-4B-GGUF
  
For example: `Qwen_3_4b-Q8_0.gguf`

> 💡 **Warning:** An important limitation. llama.cpp doesn't allow you to retrieve the -2 hidden layer needed for this model. It always outputs the last layer. Therefore, the vectors don't match those generated by comfy-ui or HF.

> 💡 **Warning:** This encoder has a corrupted built-in tokenizer that doesn't handle system tokens correctly. So, I added the ability to override the tokenizer. You can download it here
https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/tree/main/tokenizer. 

```json
{
    "model_path": "H:\\Stable_Diffusion\\text_encoders\\Z\\Qwen_3_4b-Q8_0.gguf",
    "n_ctx": 2048,
    "prompt_template": "<|im_start|>user\\n{user}<|im_end|>\\n<|im_start|>assistant\\n",
    "force_mmproj": false,
    "extract_embedding": true,
    "tokenizer_path": "I:\\LLM\\encoder\\Z-Image-Turbo-HF\\tokenizer",
    "embedding_scale": 100.0,
    "convert_emb_to_cond": true
}
```

</details>

<details>

<summary>Qwen3-VL-Embedding-8B (mtmd-encoder)</summary>

- https://huggingface.co/mradermacher/Qwen3-VL-Embedding-8B-i1-GGUF

```json
{
  "model_path": "I:\\LLM\\embedding\\Qwen3-VL-Embedding\\Qwen3-VL-Embedding-8B.i1-Q4_K_M.gguf",
  "mmproj_path": "I:\\LLM\\embedding\\Qwen3-VL-Embedding\\Qwen3-VL-Embedding-8B.mmproj-f16.gguf",
  "n_batch": 8192,
  "n_ubatch": 8192,
  "system_prompt_default": "Represent the user's input.",
  "raw_mode": true,
  "prompt_template": "<|im_start|>system\\n{system}<|im_end|>\\n<|im_start|>user\\n{images}{user}<|im_end|>\\n<|im_start|>assistant\\n",
  "force_mmproj": false,
  "image_min_tokens": 1024,
  "image_max_tokens": 2048,
  "extract_embedding": true,
  "pooling_type": 3,
  "extract_multimodal_embedding": true
}
```

</details>

<details>

<summary>Embedding Ggemma 2 (mtmd-encoder)</summary>

- https://huggingface.co/unsloth/embeddinggemma-2-GGUF

```json
{
  "model_path": "I:\\LLM\\embedding\\embeddinggemma2\\embeddinggemma-2-BF16.gguf",
  "mmproj_path": "I:\\LLM\\embedding\\embeddinggemma2\\mmproj-BF16.gguf",
  "n_batch": 8192,
  "n_ubatch": 8192,
  "max_tokens": 4096,
  "raw_mode": true,
  "prompt_template": "{user}{images}",
  "force_mmproj": false,
  "image_min_tokens": 1024,
  "image_max_tokens": 2048,
  "extract_embedding": true,
  "pooling_type": 1,
  "extract_multimodal_embedding": true
}
```

</details>

---

# Speed test and memory overflow problem:

<img width="2048" height="448" alt="03458-310245416557914" src="https://github.com/user-attachments/assets/ed94d57c-5050-4fdf-b41c-688cfc88e09e" />

LLM and CLIP cannot be split (as can be done with UNET). They must be loaded in their entirety.
But if the model is MoE, you can unload some of the experts into RAM so that they can be processed by the CPU. This way you can run large models.

In any case, make sure your VRAM doesn't overflow. If you allow your VRAM to overflow, some layers will be loaded into slower RAM, the GPU will be forced to read from RAM, which will inevitably lead to a 5-7x performance degradation!

Open **Task Manager** (Ctrl+Alt+Del) → Performance tab → GPU → set 'CUDA' engine graph. Check the memory usage during execution in middle graph. It shouldn't exceed the VRAM memory limit. Even nearing the upper limit can be considered overflow, which will cause catastrophic performance slowdowns. And in some cases, even to a crash with an **OOM (out of memory)** error.
GPU drivers often reserve a small amount of VRAM for system needs, so 100% VRAM usage will not be possible.

Model fits (good speed) ✅:

<img width="439" height="438" alt="image" src="https://github.com/user-attachments/assets/d463c17c-f591-436b-b524-f9cce2aad993" />

The bottom graph (shared memory) should be empty!

> 💡 **Nuance:** When using `use_mmap=false` the operating system may use RAM for file caching, which Task Manager may display as "used" shared memory, but this does not always mean that VRAM is full.

Memory overflow (speed down ) ❌:

<img width="450" height="434" alt="image" src="https://github.com/user-attachments/assets/f44905f2-b6b5-4e6b-b1eb-c922f643972c" />

VRAM reached its maximum and then shared memory started to fill up → performance degradation.

| Mode | Speed for Qwen3.6-35B-A3B-Q4_K_M in 16 Gb VRAM | Note |
|--------|--------|--------|
| n_cpu_moe | 50-60 tok/sec | llama.cpp build from source with `AVX, AVX2, AVX512` |
| NGL | 29 tok/sec  | llama.cpp build from source with `AVX, AVX2, AVX512` |
| Memory overflow ❌ | 10.8 tok/sec | llama.cpp build from source with `VMM` |

> 💡 **WARNING:** These ready-made **basic** VHLs may not have CPU acceleration (AVX, AVX2, AVX512) implementations. Therefore, installing them may not yield any benefit from `n_cpu_moe` or `cpu_moe`. Use VHL with optimizations enabled, or better yet, compile the project yourself for your hardware. Also, ready-made VHLs may not contain VMM (Virtual Memory Management), which will lead to a crash with an OOM (out of memory) error in case of insufficient VRAM.

| Mode | Speed for Qwen3.6-35B-A3B-Q4_K_M in 16 Gb VRAM | Note |
|--------|--------|--------|
| n_cpu_moe | 20-30 tok/sec | 💡 llama.cpp from ready-made basic VHLs **without** `AVX, AVX2, AVX512` |
| Memory overflow ❌ | **OOM crash** | 💡 llama.cpp from ready-made basic VHLs **without** `VMM` |

> 💡 **Tip:** Search for models on huggingface and choose models with better quantization, such as UD_IQ from unsloth. They will be smarter and lighter.

To make the model fit:
1. Use stronger quantization Q8->Q6->Q4->Q3... (But the stronger the quantization, the more the quality of the model may suffer; below Q4 it may already be unacceptable.)
2. Reduce `n_ctx`, but not too much, otherwise the response may be cut off.
3. In a larger context enable KV cache quantization `"type_k": 8`, `"type_v": 8`

4. Use a MoE model with expert offloading (cpu_moe = true and moe_cache_size > 0).
Instead of pinning experts to the CPU permanently, the model keeps a hot cache of experts in VRAM and streams the rest from RAM on demand. Whenever an expert is missing from the cache, it is computed on the fly and the result is written back into VRAM — so frequently used experts stay resident while rarely used ones are handled off the main path. This is more efficient than the classic NGL / n_cpu_moe approach, because the split is dynamic: experts aren't statically assigned to one side, and VRAM is spent on whichever experts actually get used.
- cpu_moe = true — unload experts to RAM so the main model's dense layers keep their VRAM.
- moe_cache_size = 8196 (MiB) — VRAM cache size. Start here and increase until VRAM is nearly full: the more experts fit in the cache, the fewer CPU round-trips you pay. Push it up until you hit an OOM, then back off by one step.
- moe_cache_cpu_share = 0.0 (0.0–1.0) — fraction of cache misses computed on the CPU rather than the GPU. 0.0 (default) routes every miss to the GPU: fastest compute, but each miss transfers the expert's weights from RAM to VRAM. Raise it to trade compute speed for fewer transfers — useful when RAM→VRAM bandwidth, not raw compute, is the bottleneck. 1.0 computes every miss on the CPU.

<details>

<summary>5. Old n_cpu_moe</summary>

Use MoE model with expert unloading (n_cpu_moe > 0 or cpu_moe = true and n_gpu_layers=-1). Some experts will be stored in RAM and processed by the CPU. This is a more efficient method than NGL.
- n_cpu_moe = 20 (You need to choose the best number) → put 20 experts on CPU, rest on GPU → All available VRAM is full, higher speed.

</details>

6. If nothing else is possible use NGL offload (n_gpu_layers > 0). Some layers will be stored in RAM and processed by the CPU.
- n_gpu_layers = -1 → try to put ALL layers on GPU (if VRAM allows)
- n_gpu_layers = 22 (You need to choose the best number) → put 22 layers on GPU, rest on CPU. 
- n_gpu_layers = 0 → all layers on CPU (slower)

Please note that in addition to the model weights, you also need to fit the mmproj projector into memory.

Please note that in addition to the model and projector weights, you also need to fit the KV cache into memory. Increasing the context increases the KV cache size.

If the memory is full before this node starts use `unload_all_models = true`.

If `debug=true` this node in calculates in console the generation time (tok/sec) from the start of inference to its completion, which also includes overhead such as graph compilation/optimization, vision encoder preprocessing (if applicable), prompt tokenization & embedding, VRAM allocation, sampling/decoding initialization etc.
LM Studio displays the net generation time, so the values in LM Studio will be higher (better tok/sec).
You can view the net generation time (`eval time` in llama.cpp verbose output) in console by enabling `verbose=true`. With `debug=true` the node also appends the native `prefill`/`eval` tok/sec to the `[DEBUG] inference` line (llama-cpp-python versions with perf counters), so `verbose` is only needed for the full llama.cpp block.

---

## Troubleshooting:

<img width="2048" height="448" alt="03528-1060011778618551" src="https://github.com/user-attachments/assets/ce5e50f4-131f-4f4e-959e-f9890d32b2fc" />

Try enabling debug output:
```
"debug": true
"verbose": true
```
And use `subprocess` mode. In other modes, some logs may be suppressed by the main system settings.

<details>

<summary>troubleshooting</summary>

### 1. Issue: ggml_new_object: not enough space in the context's memory pool (needed 330192, available 16):

If an error occurs, try it:
- increase `pool_size`
- decrease `n_ctx`

### 2. Issue: Failed to load shared library 'D:\ComfyUI\python_embeded\Lib\site-packages\llama_cpp\lib\ggml.dll 

1. Check that the files `ggml.dll, ggml-base.dll, ggml-cpu.dll, ggml-cuda.dll, llama.dll, mtmd.dll` exist at the specified path.

2. Check that you have **CUDA Toolkit** installed?
For example:
`C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0`
- Try installing: https://developer.nvidia.com/cuda-downloads
- Сheck **PATH** in Environment Variable to **CUDA Toolkit** (For example: `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin`).
- After installing CUDA Toolkit, restart your computer.

3. Check that the **NVIDIA Driver** and  CUDA Toolkit versions match:
Run command in CMD `nvidia-smi`.

4. Check that you have **Visual C++ Redistributable** installed? 
Try installing: https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist?view=msvc-170 Install both versions (x86 and x64).

5. If this dll files are **created**, but do not run:
Download: https://github.com/lucasg/Dependencies/releases
(select Dependencies_x64_Release.zip).
Unzip and run **DependenciesGui.exe**.
Drag the `ggml.dll` (**and other dll**) file into program. 
Look any red or yellow warnings? 

#### Update: #### 
**Runtime library detection for GGML CUDA support**

`ggml` requires certain CUDA runtime libraries (e.g., `cudart64_*.dll`, `cublas64_*.dll`) to function properly. These libraries are typically provided by:
- The **CUDA Toolkit** (system-wide installation), OR
- An existing **PyTorch** installation (which bundles compatible CUDA runtime libraries in its package folder).

The build scripts now automatically search for these libraries in PyTorch's directory if they are not found in the standard CUDA paths.
https://github.com/KLL535/ComfyUI_Simple_Qwen3-VL-gguf/issues/15

### 3. Issue: If automatic GPU detection fails

If automatic GPU detection fails, you may need to manually specify your GPU architecture.
Find your Compute Capability (for example 8.6 for RTX 3050). Replace 86 with your value.

```
set CMAKE_ARGS=-DGGML_CUDA=on -DCMAKE_CUDA_ARCHITECTURES=86 
set FORCE_CMAKE=1
python -m pip install .
```
GPU → CMake Value
```
RTX 50-series (Blackwell) → 120
RTX 40-series → 89
RTX 30-series → 86
RTX 20-series → 75
```

https://github.com/KLL535/ComfyUI_Simple_Qwen3-VL-gguf/issues/15

</details>

---

Maybe it will be useful to someone.

[!] Tested only on Windows. Tested only on RTX5080/RTX2060. Tested on Python 3.13

# Dependencies & Thanks:
- https://github.com/JamePeng/llama-cpp-python
- https://github.com/ggml-org/llama.cpp
- https://huggingface.co/Qwen
- https://github.com/jesdga95/basalt
- https://github.com/Niko1221/Strata
