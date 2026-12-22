# Nightly

# V4.0
- Fix variants plaseholders
- Added new backend Strata
- Fix highlighting of the red button when there are differences from the preset.
- Fix config for Basalt
- Added new backend Basalt (only for RTX50xx)

## Memory loading (2026-12-09)
- Replace the deprecated `use_mmap`/`use_mlock` configurator toggles with `load_mode` (`-1=AUTO`, `1=MMAP`, `0=NONE`, `3=MMAP_MLOCK`, `2=MLOCK`, `4=DIRECT_IO`) and `lazy_mode` (`1=AUTO`, `2=ON`, `0=OFF`) dropdowns in the Memory & Context group. llama-cpp-python ≥0.4.x ignores the legacy flags, so the new settings actually take effect (large per-layer embedding tables are read from disk on demand instead of staying resident in RAM).
- Node defaults are now `load_mode=0=NONE` + `lazy_mode=2=ON`, applied in the backend whenever a preset sets neither (explicit values still win). Measured on Windows/Qwen4-35B-A3B: fastest generation and ~50% lower VRAM reserve than `MMAP` + lazy `ON` (mmap span overallocation and prefill page faults).
- Legacy `use_mmap`/`use_mlock` keys in existing presets are translated to `load_mode` in the backend; forks without `load_mode` support fall back to the legacy flags.

## Qwen4 (2026-12-05)
- Require `llama-cpp-python>=0.4.10` (Qwen4 split target, external MTP and reasoning controls).
- Add `chat_handler="qwen4"`: main GGUF with embedded PLE + mmproj, optional external MTP draft. Llama builds the generic MTMD handler from `chat_handler_kwargs`; media options stay on that handler.
- Add the `🪷 Qwen4` widget group: `qwen4_reasoning_effort` (`off`/`low`/`high`/`xhigh`, default `high`), `qwen4_preserve_thinking`, `qwen4_reasoning_budget`, `qwen4_reasoning_start_in_prompt`, `qwen4_reasoning_start/end`, `qwen4_reasoning_budget_message`, `qwen4_keep_reasoning`.
- Add `allow_video`, `video_no_soundtrack`, `video_ffmpeg_bin_dir`, `draft_n_ubatch`, `draft_cpu_moe`, `draft_n_cpu_moe` to the existing media/speculative groups. Native video is sent as a `data:video` URL for Qwen4.
- Keep `</think>` visible across streaming chunks, expose reasoning as a new node output and add `debug_reasoning`, `debug_usage`, `debug_spec_stats`, `debug_native_log`, `debug_log_filters` console options.

## Preset Manager (2026-11-28)
- Virtual folder hierarchy for prompt presets: nested and empty folders, per-folder preset counters.
- `📂 Manage` modal with a folder tree and a preset list; name/text filter and sorting by name or text length are remembered between sessions.
- Token estimate column (`~N tok`) next to each preset.
- Presets can be dragged to a folder to move, Alt+dragged to copy with `(copy1)`/`(copy2)` suffixes, opened by double-click, and managed from a right-click menu.
- Multi-selection with Ctrl+click, Shift+click and Ctrl+A; F2 / Delete / Enter / Ctrl+S / Ctrl+Shift+S shortcuts.
- Deleting a non-empty folder offers "Move presets to Root" or "Delete all"; name conflicts are skipped and reported.
- Editable preview with two prompt fields, a `New / Revert / Save / Save As` bar, folder-aware Save As, A−/A+ font controls and a draggable field splitter.
- Movable and resizable manager window; panel splitter, preview height, font size and layout persist in localStorage.
- Backward compatible: existing flat presets stay at Root, built-in prompts are unchanged, no new dependencies.

Screenshots:
![Folder tree and counters](docs/screenshots/01-manager-tree.png)


- `debug` output now appends llama.cpp's native `prefill`/`eval` tok/sec, so the net generation rate no longer needs `verbose=true`.
- Add pipe to batch modes.
- New batch modes.
- The multimodal embedder has been updated for the new library.
- Refactor qwen3vl_run.py
- Revert force_mmproj
- Fix raw mode
- Fix generic handler
- Group collapse redirects widget links to a fixed anchor point.
- Refactor JS
- Custom DOM dialogs
- Merge pull request: Centralized chat handler selection + Unified streaming + Text prompt builder + Refactored text modes
- Name-based serialization fix + native video mode with ffmpeg + memory-free endpoint for the cleanup button
- Qwen3-TTS: add audio output, `extract_tts`, `mmproj_use_gpu`, `mmproj_flash_attn`, `mmproj_batch_max_tokens`, `language` config
- Add `answer_delimiter` config
- Add `streaming_mode`, refactor subprocess mode - the process is now interruptible.
- Add speculative decoding
- Add dynamic image, audio, video input
- Add "user_prompt_template" input
- Add "bypass" input
- Add "Fix Batch Images" node
- Add "remove_thinking" config
- Fix bugs
- Added new configurator `🌐 System Preset Config (Advanced)`
- Fix default value
- New design for `🌐 LLM Config (Advanced)`
- Added new configurator `🌐 LLM Config (Advanced)`
- Added `words_to_ban` config (logit_bias).
- Added `📸 Simple Gif Maker` node.
- Added `📸 Load Video Fragment` node.
- Added Bernini presets.
- Add `_user_prompt_template` functionality. Now you can modify the user_prompt using a specified template (the name of which matches the system_preset)
- Add `variables` input. You can now set any user placeholders in {} in the system and user prompts.
- Added autocomplete placeholders `width`, `height`, `image_num`, `ref_num`, `audio_num`, `frame_num`, `user_prompt`. By default, placeholder replase is disabled for backward compatibility. It can be enabled by passing user variables to the `variables` input (just like the config input) or by using `_user_prompt_template`, or by forcing it by entering `"enable_variables": true,` in config.
- Added the `add_image_id`, `add_audio_id`, and `add_frame_id` configurations, which allow you to number the corresponding content according to a specified template before inserting it.
- An additional configuration file has been added to the following path: `ComfyUI\user\SimpleQwenVL_configs\system_prompts_user.json`. 
- Add `variables` input. 
- Improvement of video input (part 1)
- Fix UnicodeDecodeError error in subprocess
- Add node `Ideogram 4 JSON Preview` and `Ideogram 4 JSON Swap XY Coordinates`
- Present_penalty/presence_penalty issue
# V3.9
- Fix f-string: unmatched caused by nested double quotes
- Fix disappearance of "\n" line breaks in raw_mode
# V3.8
- Added example `qwen_vl_test_translate`
- Added modes: `save1`, `save2`, `save3`
- Added example `qwen_vl_test_image_storytaler`
- Added utils: `Simple Text To Batch`, `Simple Text Insert`, `Simple Text Replace`, `Simple Join Strings`
- Added simple LLM configurator
- Improved error output
# V3.7
- Added `force_mmproj` settings.
- Added support for `n_cpu_moe`, `cpu_moe` (requires llama_cpp_python update to 0.3.37)
- Standard parameter names are now supported
- Added debug calculate `token/sec`
- Added options for running encoder (to obtain `embeddings` or `conditioning`)
- Added video input (while llama.cpp doesn't have native support yet, you can pass a reduced set of frames, see example)
- Added audio input (see example)
- Added `split_mode` settings for multi GPU
# V3.6
- Add Gemma4 support.
- Fix raw_mode in text mode.
# V3.5
- Adding a new mode "raw_mode": true which allows you to set custom prompt templates. The Joycaption model now works correctly (see new configs below).
- Three execution modes have been added: subprocess — inference runs in a separate process (safe, isolated); direct_clean — in the main process with model unloading after each run; keep_vram — the model remains in VRAM for repeated use.
- Added config_override - the ability to add/override any configuration parameters via a text input directly in the node
- Integrated json_repair to automatically repair invalid JSON in config_override and system_prompts_user.json
- Expanded documentation on configuration fields and operating modes
# V3.2
- add Qwen3.5
# V3.1
- adding paths to torch to search for libraries
# V3.0
- new qwen3vl_node
# V2.4
- add `Simple Style Selector`
- add `Simple Camera Selector`
# V2.3
- add `simplified version`
# V2.1
- the method of passing images to the subprocess has been changed
- input `script` has been added
# V2.0
- add non visual models
# V1.8
- add mistral3 model
# V1.7
- add properties `top_k`
- add properties `pool_size`
# V1.6
- add `Model Preset Loader`
# V1.5
- add up to 3 optional image
# V1.4
- add Joecaption model
# V1.3
- add properties top_p
- add properties repeat_penalty
- add advanced options (Master Prompt Loader Advanced)
- add style preset (Master Prompt Loader Advanced)
# V1.2
- add system_prompt preset (Master Prompt Loader)
# V1.1
- add properties `unload_all_models`
# V1.0
- add properties `system prompt` - it can now be changed
- add properties `seed`
- change of order: `user prompt` <-> `image`
- add properties `image_max_tokens`
- add properties `n_batch`
- set `swa_full=True`
- set `force_reasoning=True`
- set `verbose=False`
- fix error with decode (set `ensure_ascii=True`)
