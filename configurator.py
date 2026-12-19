#configurator.py

from .qwen3vl_node import old_names_patch, config_override_repair, load_cached_section, load_unbanned_section, invalidate_cache, get_config_files, _user_config_file, CATEGORY_NAME, NODE_USER_DIR_NAME

import os
import json
import hashlib
import folder_paths
from typing import List, Optional, Union, Dict, Any
from server import PromptServer
from aiohttp import web

# -----------
# -- LISTS --
# -----------

_ADVANCED_DEFAULTS = {
    # model / paths
    "model_path": "",
    "mmproj_path": "",
    # memory / context
    "n_ctx": 8192,
    "n_batch": 2048,
    "n_ubatch": 512,
    "n_keep": 256,
    "logits_all": False,
    "offload_kqv": True,
    "load_mode": -1,        # "-1=AUTO" -> -1
    "lazy_mode": 1,         # "1=AUTO" -> 1
    "use_mmap": False,      # Старая версия для совместимости diff_config
    "use_mlock": False,     # Старая версия для совместимости diff_config
    "pool_size": 4194304,
    "swa_full": False,
    "type_k": 1,            # "1=F16" -> 1
    "type_v": 1,
    # sampling
    "max_tokens": 2048,
    "temperature": 0.7,
    "top_p": 0.92,
    "min_p": 0.05,
    "top_k": 0,
    "repeat_penalty": 1.1,
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
    "words_to_ban": "",
    "enable_thinking": False,
    "reasoning_effort": "high",
    "reasoning_effort_custom": "",
    "preserve_thinking": False,
    "reasoning_budget": -1,
    "reasoning_start_in_prompt": False,
    "reasoning_start": "<think>",
    "reasoning_end": "</think>",
    "reasoning_budget_message": "",
    "reasoning_start_max_tokens": 32,
    "remove_thinking": False,
    "answer_delimiter": "",
    "reasoning_tokenizer_patch": True,
    "force_reasoning": False,
    # gpu / offload / multi-gpu
    "n_gpu_layers": -1,
    "n_cpu_moe": 0,
    "cpu_moe": False,
    "moe_cache_size": 0,
    "moe_cache_cpu_share": 0.0,
    "n_threads": 8,
    "flash_attn_type": -1,   # "-1=AUTO" -> -1
    "split_mode": 0,         # "0=NONE" -> 0
    "main_gpu": 0,
    "cuda_device": "",
    "tensor_split": "",
    # chat format
    "chat_handler": "none",
    "chat_format": "none",
    "system_prompt_default": "",
    "system_preset_to_user_prompt": False,
    "user_prompt_after_content": True,
    "add_vision_id": "auto",
    # templates
    "raw_mode": False,
    "prompt_template": "",
    "stop": "",
    # multimodal / media
    "force_mmproj": False,
    "image_min_tokens": 0,
    "image_max_tokens": 0,
    "max_images": 10,
    "max_frames": 24,
    "max_audios": 3,
    "audio_sample_rate": 0,
    "image_quality": 95,
    "frame_quality": 75,
    "video_mode": "native",
    "video_fps_target": 1.0,
    "video_timestamp_interval_ms": 5000,
    "video_ffmpeg_bin_dir": "",
    "video_no_soundtrack": True,
    "mmproj_batch_max_tokens": 1024,
    "image_content_key": "image_url",
    "audio_content_key": "input_audio",
    "video_content_key": "video",

    # speculative decoding
    "speculative_enabled": False,
    "speculative_type": 3, # "3=MTP (Multi-token Prediction)" -> 3
    "ngram_size_n": 8,
    "ngram_size_m": 16,
    "draft_model_path": "",
    "draft_n_max": 2,
    "draft_p_min": 0.0,
    "draft_n_gpu_layers": -1,
    "draft_n_ubatch": 0,
    "draft_cpu_moe": False,
    "draft_n_cpu_moe": 0,
    "draft_backend_sampling": True,
    "ngram_min_hits": 1,
    "ngram_max_entries_per_key": 4,
    "ctx_checkpoints": 0,
    "checkpoint_on_device": False,
    # embeddings
    "extract_embedding": False,
    "pooling_type": 0,
    "tokenizer_path": "",
    "embedding_scale": 1.0,
    "convert_emb_to_cond": False,
    # tts
    "extract_tts": False,
    "mmproj_use_gpu": True,
    "mmproj_flash_attn": True,
    "language": "",
    # variables / ids
    "enable_variables": False,
    "add_image_id": "",
    "add_frame_id": "",
    "add_audio_id": "",
    # debug / system
    "verbose": False,
    "debug": True,
    "debug_output": False,
    "debug_reasoning": False,
    "debug_native_log": False,
    "debug_log_filters": "",
    "raw_output": False,
    "streaming_mode": True,
    "clearing_cache": True,
    "force_gc_start": False,
    "force_gc_unload": False,
    "batch_limit": 10,
    "interrupt_mode": "interrupt",
    "script": "qwen3vl_run.py",

    "server_dir": "",
    "server_python_exe": "",
    "server_engine_bin": "",
    "server_host": "127.0.0.1",
    "server_port": 8080,
    "basalt_kv": "auto",
    "basalt_vision": "dynamic",
    "server_ready_timeout": 240,
    "server_request_timeout": 30,
    "server_chat_timeout": 1800,
    "server_extra_args": "",
    "server_unload_strategy": "kill",

    "ram_reserve_mib": 2048,
    "vram_reserve_mib": -1,
    "stall_seconds": 120,
}

GGML_TYPES = {
    "0=F32": 0,
    "1=F16": 1,
    "2=Q4_0": 2,
    "3=Q4_1": 3,
    "6=Q5_0": 6,
    "7=Q5_1": 7,
    "8=Q8_0": 8,
    "9=Q8_1": 9,
    "10=Q2_K": 10,
    "11=Q3_K": 11,
    "12=Q4_K": 12,
    "13=Q5_K": 13,
    "14=Q6_K": 14,
    "15=Q8_K": 15,
    "16=IQ2_XXS": 16,
    "17=IQ2_XS": 17,
    "18=IQ3_XXS": 18,
    "19=IQ1_S": 19,
    "20=IQ4_NL": 20,
    "21=IQ3_S": 21,
    "22=IQ2_S": 22,
    "23=IQ4_XS": 23,
    "24=I8": 24,
    "25=I16": 25,
    "26=I32": 26,
    "27=I64": 27,
    "28=F64": 28,
    "29=IQ1_M": 29,
    "30=BF16": 30,
    "34=TQ1_0": 34,
    "35=TQ2_0": 35,
    "39=MXFP4": 39,
    "40=NVFP4": 40,
    "41=Q1_0": 41,
    "42=Q2_0": 42,
}

CHAT_HANDLERS = [
    "none",
    "generic",
    "gemma4", "gemma3",
    "qwen4", "qwen35", "qwen3", "qwen25", "qwen3asr",
    "llava16", "llava15",
    "moondream",
    "minicpmv26", "minicpmv45", "minicpmv46",
    "glm41v", "glm46v",
    "granite",
    "lfm2vl", "lfm25vl",
    "paddleocr",
    "obsidian",
    "nanollava",
    "llama3visionalpha",
    "step3vl",
]

CHAT_FORMATS = [
    "none",
    "llama-2", "llama-3", "llama-4",
    "qwen",
    "alpaca", "vicuna",
    "oasst_llama",
    "baichuan-2", "baichuan",
    "openbuddy",
    "redpajama-incite",
    "snoozy",
    "phind",
    "intel",
    "open-orca",
    "mistrallite",
    "zephyr",
    "pygmalion",
    "chatml",
    "mistral-instruct",
    "chatglm3",
    "openchat",
    "saiga",
    "gemma",
]

SPLIT_MODES = {
    "0=NONE":  0,
    "1=LAYER": 1,
    "2=ROW":   2,
    "3=TENSOR":3,
}

POOLING_TYPES = {
    "-1=UNSPECIFIED": -1,
    "0=NONE": 0,
    "1=MEAN": 1,
    "2=CLS":  2,
    "3=LAST": 3,
    "4=RANK": 4,
}

FLASH_ATTN_TYPES = {
    "-1=AUTO": -1,
    "0=DISABLED": 0,
    "1=ENABLED": 1,
}

# Option order keeps saved workflows degrading gracefully: a stored
# boolean false (index 0) maps to AUTO and true (index 1) to MMAP,
# matching the deprecated use_mmap widget these replace.
LOAD_MODES = {
    "-1=AUTO": -1,
    "1=MMAP": 1,
    "0=NONE": 0,
    "3=MMAP_MLOCK": 3,
    "2=MLOCK": 2,
    "4=DIRECT_IO": 4,
}

LAZY_MODES = {
    "1=AUTO": 1,
    "2=ON": 2,
    "0=OFF": 0,
}

SPECULATIVE_TYPES = {
    "0=NONE (Disabled)": 0,
    # Draft-family (Model-based)
    "1=DRAFT_SIMPLE (Legacy standalone)": 1,
    "2=DRAFT_EAGLE3 (Requires specific EAGLE-3 GGUF)": 2,
    "3=MTP (Multi-token Prediction)": 3,
    "4=DFLASH (Block-diffusion draft)": 4,
    "5=DSPARK (Markov/confidence heads)": 5,
    # N-gram family (Statistical, no draft model needed)
    "6=NGRAM_SIMPLE (Basic, less efficient)": 6,
    "7=NGRAM_MAP_K (Recommended N-gram)": 7,
    "8=NGRAM_MAP_K4V (N-gram with 4 continuations)": 8,
    "9=NGRAM_MOD (Experimental modulo)": 9,
    "10=NGRAM_CACHE (Experimental 3-level cache)": 10,
}

ADD_ID_MODES = ["auto", "true", "false"]

def _parse_extra(value):
    """Parse JSON dict for extra. Returns dict or None."""
    if value is None:
        return None
    s = str(value).strip()
    if not s:
        return None

    # try plain json
    try:
        parsed = json.loads(s)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass

    # try repair (same as config_override)
    try:
        repaired = config_override_repair(s)
        if isinstance(repaired, dict):
            return repaired
    except Exception:
        pass

    return None


class Qwen3VL_AdvancedConfig:
    """
    Advanced grouped LLM configurator.
    """

    @classmethod
    def INPUT_TYPES(s):

        try:
            model_presets = load_unbanned_section('_model_presets')
            model_presets_names = ["None"] + sorted(model_presets.keys())
        except:
            model_presets_names = ["None"]

        return {
            "required": {
                # ==================================================
                # MODEL_PRESET_LIST
                # ==================================================
                "model_preset": (model_presets_names, {
                    "default": model_presets_names[0],
                    "tooltip": "Select model preset",
                }),
                # ==================================================
                # GROUP 1: MODEL / PATHS
                # ==================================================
                "📁 Model & Paths": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Show/hide group: model and projector paths.",
                }),
                "script": (["qwen3vl_run.py", "basalt_run.py", "strata_run.py"], {
                    "default": "qwen3vl_run.py",
                    "tooltip": "Backend script for inference.\n"
                               "• qwen3vl_run.py — llama-cpp-python - more versatile\n"
                               "• basalt_run.py  — Basalt server (only for RTX50x) - more faster",
                }),
                "model_path": ("STRING", {
                    "default": "",
                    "placeholder": "models/Qwen3-VL.gguf",
                    "tooltip": "Path to GGUF model file. Relative paths are supported (relative to custom_nodes dir). Sharded files (...-00001-of-00002) are supported, It is sufficient to specify the first file.",
                }),
                "mmproj_path": ("STRING", {
                    "default": "",
                    "placeholder": "models/mmproj.gguf (optional)",
                    "tooltip": "Path to multimodal projector file. Required for vision models.",
                }),
                # ==================================================
                # GROUP 2: MEMORY / CONTEXT
                # ==================================================
                "🗄️ Memory & Context": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Show/hide group: context, batches, memory pool, KV cache.",
                }),
                "n_ctx": ("INT", {
                    "default": 8192,
                    "min": 512,
                    "max": 1048576,
                    "step": 512,
                    "tooltip": "Context size. Rule: image_tokens + input_tokens + max_tokens <= n_ctx. Qwen4: 20480 recommended (images, frames, history and reply share it).",
                }),
                "n_batch": ("INT", {
                    "default": 2048,
                    "min": 0,
                    "max": 65536,
                    "step": 32,
                    "tooltip": "Batch size for prompt processing. Lower = less VRAM, higher = faster. Qwen4: 256.",
                }),
                "n_ubatch": ("INT", {
                    "default": 512,
                    "min": 0,
                    "max": 65536,
                    "step": 32,
                    "tooltip": "Micro-batch size for advanced memory management. Qwen4: 128 (the external MTP draft inherits it).",
                }),
                "n_keep": ("INT", {
                    "default": 256,
                    "min": 0,
                    "max": 131072,
                    "step": 1,
                    "tooltip": "Number of tokens to keep in KV-cache from the initial prompt. Useful for few-shot / long-context scenarios.",
                }),
                "offload_kqv": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Offload KV Cache to GPU. Turn OFF to save VRAM (will be slower).",
                }),
                "type_k": (list(GGML_TYPES.keys()), {
                    "default": "1=F16",
                    "tooltip": "KV-cache quantization type for K. Some variants may not work.",
                }),
                "type_v": (list(GGML_TYPES.keys()), {
                    "default": "1=F16",
                    "tooltip": "KV-cache quantization type for V. Some variants may not work.",
                }),
                "basalt_kv": (["auto", "int8", "fp8", "fp16", "nvfp4", "k8v4", "k8v5"], {
                    "default": "auto",
                    "tooltip": "Basalt only. KV-cache quantization type. Passed as --kv to the Basalt server.",
                }),
                "load_mode": (list(LOAD_MODES.keys()), {
                    "default": "-1=AUTO",
                    "tooltip": "How llama.cpp loads model weights. NONE = buffered direct read into backend buffers; measured fastest with ~50% lower VRAM reserve than MMAP on Windows. AUTO = library default. MMAP = file-backed, pages loaded on demand (near-instant start, but page faults during prefill). MLOCK variants lock pages in RAM. Replaces the deprecated use_mmap/use_mlock toggles (legacy preset keys are translated automatically).",
                }),
                "lazy_mode": (list(LAZY_MODES.keys()), {
                    "default": "1=AUTO",
                    "tooltip": "Lazy reading of large tensors such as per-layer token embeddings: ON reads rows from disk on demand instead of keeping the whole tensor resident in RAM. AUTO enables it for tensors over 4 GiB. OFF keeps lazy tensors fully resident (fastest steady-state, +RAM).",
                }),
                "pool_size": ("INT", {
                    "default": 4194304,
                    "min": 0,
                    "max": 104857600,
                    "step": 1024,
                    "tooltip": "Memory pool size for llama.cpp. Increase if you get 'ggml_new_object: not enough space'. 0 = default.",
                }),
                "logits_all": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "If True, llama.cpp evaluates logits for ALL tokens (not only the last one). Required for perplexity evaluation and some scoring tasks, but significantly increases VRAM and time.",
                }),
                "swa_full": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Enable full Sliding Window Attention context. Required for some models to prevent truncation.",
                }),

                # ==================================================
                # GROUP 3: SAMPLING
                # ==================================================
                "🎲 Sampling & Generation": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Show/hide group: generation limits and sampling parameters.",
                }),
                "max_tokens": ("INT", {
                    "default": 2048,
                    "min": 16,
                    "max": 131072,
                    "step": 16,
                    "tooltip": "Maximum number of tokens to generate. Thinking models usually need more. Qwen4: the whole reply, including reasoning.",
                }),
                "temperature": ("FLOAT", {
                    "default": 0.7,
                    "min": 0.0,
                    "max": 2.0,
                    "step": 0.05,
                    "round": 0.01,
                    "tooltip": "Sampling temperature. Lower = deterministic, higher = creative.",
                }),
                "top_p": ("FLOAT", {
                    "default": 0.92,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.01,
                    "tooltip": "Nucleus sampling cumulative probability cutoff.",
                }),
                "min_p": ("FLOAT", {
                    "default": 0.05,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.01,
                    "tooltip": "Minimum probability for a token to be considered (filters out unlikely tokens).",
                }),
                "top_k": ("INT", {
                    "default": 0,
                    "min": 0,
                    "max": 500,
                    "step": 1,
                    "tooltip": "Limit to top-K most likely tokens. 0 disables top-k filtering.",
                }),
                "repeat_penalty": ("FLOAT", {
                    "default": 1.1,
                    "min": 0.0,
                    "max": 3.0,
                    "step": 0.05,
                    "tooltip": "Penalty for repeating tokens. Values >1 discourage repetition.",
                }),
                "presence_penalty": ("FLOAT", {
                    "default": 0.0,
                    "min": -2.0,
                    "max": 2.0,
                    "step": 0.05,
                    "tooltip": "Penalty based on token presence. Positive values encourage new topics.",
                }),
                "frequency_penalty": ("FLOAT", {
                    "default": 0.0,
                    "min": -2.0,
                    "max": 2.0,
                    "step": 0.05,
                    "tooltip": "Penalty based on token frequency. Positive values reduce repetition.",
                }),
                "words_to_ban": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "placeholder": "woman,Woman,man,Man",
                    "tooltip": "Comma-separated list of banned words. Applies logit_bias of -100 to their tokens.",
                }),

                # ==================================================
                # GROUP 4: GPU / OFFLOAD / MULTI-GPU
                # ==================================================
                "⚙️ Hardware & Acceleration": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Show/hide group: GPU layers, MoE offload, threads, multi-GPU.",
                }),
                "n_gpu_layers": ("INT", {
                    "default": -1,
                    "min": -1,
                    "max": 10240,
                    "step": 1,
                    "tooltip": "Number of layers to offload to GPU. -1 = all, 0 = CPU only. Qwen4: 'all' with n_cpu_moe 9 (vision) or 10 (text + MTP).",
                }),
                "n_cpu_moe": ("INT", {
                    "default": 0,
                    "min": 0,
                    "max": 10240,
                    "step": 1,
                    "tooltip": "For MoE models: number of experts to keep on CPU. Saves VRAM. Slower than full GPU offload, but faster and more stable than letting the OS swap when VRAM is overcommitted. Qwen4: 9 for image chat, 10 for short text with MTP.",
                }),
                "cpu_moe": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "For MoE models: unload ALL experts into RAM. Minimal VRAM usage.",
                }),
                "moe_cache_size": ("INT", {
                    "default": 0,
                    "min": 0,
                    "max": 1048576,
                    "step": 1,
                    "tooltip": "Size of the MoE expert cache in MB. 0 = disabled."
                }),
                "moe_cache_cpu_share": ("FLOAT", {
                    "default": 0.0,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.1,
                    "tooltip": "The proportion of MoE cache misses computed on the CPU (0.0–1.0)."
                }),
                "n_threads": ("INT", {
                    "default": 8,
                    "min": 1,
                    "max": 256,
                    "step": 1,
                    "tooltip": "Number of CPU threads to use for inference (and prompt processing).",
                }),
                "flash_attn_type": (list(FLASH_ATTN_TYPES.keys()), {
                    "default": "-1=AUTO",
                    "tooltip": "Flash Attention backend for llama.cpp. Requires a compatible build.",
                }),
                "split_mode": (list(SPLIT_MODES.keys()), {
                    "default": "0=NONE",
                    "tooltip": "GPU splitting mode: 0=NONE, 1=LAYER, 2=ROW.",
                }),
                "main_gpu": ("INT", {
                    "default": 0,
                    "min": 0,
                    "max": 16,
                    "step": 1,
                    "tooltip": "Index of the primary GPU when split_mode=NONE.",
                }),
                "cuda_device": ("STRING", {
                    "default": "",
                    "placeholder": "0 or 0,1 (empty = not set)",
                    "tooltip": "Sets CUDA_VISIBLE_DEVICES before init. Single index or comma-separated list.",
                }),
                "tensor_split": ("STRING", {
                    "default": "",
                    "placeholder": "[0.7, 0.3] (empty = auto)",
                    "tooltip": "Fractions of the model to offload to each GPU (split_mode=LAYER).",
                }),
                "ram_reserve_mib": ("INT", {
                    "default": 2048, "min": 0, "max": 32768, "step": 256,
                    "tooltip": "Basalt only. How much RAM to leave for Windows. Protection against swapping and OS freezing. "
                }),
                "vram_reserve_mib": ("INT", {
                    "default": -1, "min": -1, "max": 8192, "step": 1,
                    "tooltip": "Basalt only. How much VRAM should be left free on the primary GPU. -1 = auto — Basalt will automatically set 700 MiB on Windows for Qwen4"
                }),
                "stall_seconds": ("INT", {
                    "default": 120, "min": 0, "max": 600, "step": 10,
                    "tooltip": "Basalt only. Hang timeout. If the Python server crashes, the engine will terminate itself and release the GPU."
                }),

                # ==================================================
                # GROUP 5: CHAT FORMAT
                # ==================================================
                "💬 Chat, Prompts & Variables": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Show/hide group: chat handlers, formats, system prompts, and variables.",
                }),
                "chat_handler": (CHAT_HANDLERS, {
                    "default": "none",
                    "tooltip": "Chat handler for multimodal models. Qwen4: select 'qwen4' — the GGUF template and mmproj are used directly (no extra projector path on the handler).",
                }),
                #"chat_format": (CHAT_FORMATS, {
                #    "default": "none",
                #    "tooltip": "Chat format for text-only models.",
                #}),
                "system_prompt_default": ("STRING", {
                    "multiline": False,
                    "default": "",
                    "tooltip": "Default system prompt for the model.",
                }),
                "system_preset_to_user_prompt": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Move the system preset from the system prompt role to the user prompt role.",
                }),
                "user_prompt_after_content": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Insert user_prompt after the image/audio/video content. False = before.",
                }),
                "enable_variables": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Enable substitution of {placeholders} in system and user prompts.",
                }),
                "add_vision_id": (ADD_ID_MODES, {
                    "default": "auto",
                    "tooltip": "Add vision ID token. 'auto' = script decides (True if images != 1 or video > 0).",
                }),
                "add_image_id": ("STRING", {
                    "default": "",
                    "placeholder": "\\n[Image {num}]:",
                    "tooltip": "Template to label images before insertion. {num} = image index (0,1,2...)",
                }),
                "add_frame_id": ("STRING", {
                    "default": "",
                    "placeholder": "\\n[Video {video_num}, Frame {frame_num}]:",
                    "tooltip": "Template to label video frames before insertion. {video_num} = video index (0,1,2...). {frame_num} = frame index (0,1,2...)",
                }),
                "add_audio_id": ("STRING", {
                    "default": "",
                    "placeholder": "\\n[Audio {num}]:",
                    "tooltip": "Template to label audio clips before insertion. {num} = audio index (0,1,2...)",
                }),

                # ==================================================
                # GROUP 6: Thinking & Template Parameters
                # ==================================================
                "💭 Thinking": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Show/hide group: Qwen4 reasoning controls. Requires chat_handler='qwen4' and llama-cpp-python >= 0.4.10.",
                }),
                "enable_thinking": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Master on/off switch for the model's reasoning pass. "
                               "When OFF, the template does not open a reasoning block and "
                               "reasoning_effort is ignored. Requires more output tokens.",
                }),
                "reasoning_effort": (["off", "low", "high", "xhigh"], {
                    "default": "high",
                    "tooltip": "How much the model thinks when enable_thinking is ON. "
                               "Only the 4 levels accepted by Qwen4's template are listed here. "
                               "For other models (e.g. Muse Glimmer, gpt-oss) that accept 'medium' use reasoning_effort_custom. "
                               "This widget is ignored when enable_thinking is OFF.",
                }),
                "reasoning_effort_custom": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "tooltip": "Custom effort string, overrides reasoning_effort. "
                               "Use for values not in the dropdown (e.g. 'medium', 'adaptive', 'no_think'). "
                               "Setting this to 'off'/'none'/'false'/'disabled' is equivalent to "
                               "enable_thinking = False.",
                }),
                "remove_thinking": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Extract <think>...</think> (or reasoning_start/reasoning_end) "
                               "and <|channel>...<channel|> blocks from the output text "
                               "and return them as a separate 'reasoning' field. "
                               "Independent of enable_thinking: works even if the model thinks "
                               "despite thinking being disabled (some models ignore the toggle).",
                }),
                "preserve_thinking": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Qwen4 template variable preserve_thinking. When False, reasoning from earlier assistant turns is dropped (kept only on and after the last user turn).",
                }),
                "force_reasoning": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "For Qwen3: force reasoning mode even on simple queries.",
                }),
                "reasoning_budget": ("INT", {
                    "default": -1,
                    "min": -1,
                    "max": 131072,
                    "step": 1,
                    "tooltip": "Reasoning_budget in tokens. -1 = no separate limit, 0 = start the answer immediately. max_tokens still limits the whole reply.",
                }),
                "reasoning_start_in_prompt": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Tell the engine that the template already opened <think> in the prompt.",
                }),
                "reasoning_budget_message": ("STRING", {
                    "default": "",
                    "tooltip": "Optional message inserted before reasoning_end when the reasoning budget is exhausted.",
                }),
                "reasoning_start_max_tokens": ("INT", {
                    "default": 32,
                    "min": 1,
                    "max": 4096,
                    "step": 1,
                    "tooltip": "Maximum tokens scanned at the start of generation to find the reasoning_start marker. "
                               "If the model does not emit it within this many tokens, the reasoning sampler stays "
                               "inactive and the output is treated as a normal reply. Raise it for models that emit "
                               "a long preamble before <think>. Ignored when reasoning_budget = -1.",
                }),
                "reasoning_start": ("STRING", {
                    "default": "<think>",
                    "tooltip": "Reasoning start marker used for streaming and output splitting.",
                }),
                "reasoning_end": ("STRING", {
                    "default": "</think>",
                    "tooltip": "Reasoning end marker. The tokenizer keeps it visible across streaming chunks.",
                }),
                "answer_delimiter": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "tooltip": "Use this for non-standard models to clean up the output. Enter the token where the real answer starts, and the node will automatically cut out all thinking processes and technical tags generated prior to it.",
                }),
                "reasoning_tokenizer_patch": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Keep the reasoning_end marker visible when it straddles streaming chunks "
                               "(patches the llama.cpp tokenizer's detokenize). "
                               "Cost is negligible (~one int comparison per detokenize call). "
                               "Disable only if you hit a tokenizer-related bug.",
                }),

                # ==================================================
                # GROUP 7: PROMPT TEMPLATE
                # ==================================================
                "📝 Prompt Template": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Show/hide group: custom raw prompt templates and stop sequences.",
                }),
                "raw_mode": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Enable custom raw prompt template mode (bypasses chat handlers).",
                }),
                "prompt_template": ("STRING", {
                    "multiline": False,
                    "default": "",
                    "tooltip": "Custom prompt template. Must include {system}, {images}, {user}.",
                }),
                "stop": ("STRING", {
                    "multiline": False,
                    "default": "",
                    "tooltip": 'Stop sequences. JSON list: ["</s>", "[INST]"] or comma-separated. Empty = use handler defaults.',
                }),

                # ==================================================
                # GROUP 8: MULTIMODAL / MEDIA
                # ==================================================
                "🖼️ Multimodal & Media": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Show/hide group: image/audio/video limits and quality.",
                }),
                "force_mmproj": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Load mmproj even without media inputs. For backward compatibility.",
                }),
                "basalt_vision": (["dynamic", "off", "cpu", "0", "1", "2", "3"], {
                    "default": "dynamic",
                    "tooltip": "Basalt only. Vision mode (--vision flag):\n"
                               "• dynamic — encoder inside the engine on the main GPU, "
                               "borrows the expert cache's last slots per image (recommended, "
                               "no extra VRAM at rest)\n"
                               "• off     — no image input; images are rejected with HTTP 400\n"
                               "• cpu     — sidecar bin/basalt-vision on the CPU (much slower, no VRAM cost)\n"
                               "• 0,1,2,3 — sidecar basalt-vision on that GPU (costs a slice of its expert cache)\n"
                               "Note: changing the mode can change the last bits of a greedy answer, "
                               "since the expert cache size shifts (docs: Vision).\n"
                               "For GPU indices >3 or a custom binary, use server_extra_args: --vision <N>",
                }),
                "image_min_tokens": ("INT", {
                    "default": 0,
                    "min": 0,
                    "max": 65536,
                    "step": 1,
                    "tooltip": "Minimum tokens for image embeddings. 0 = not set.",
                }),
                "image_max_tokens": ("INT", {
                    "default": 0,
                    "min": 0,
                    "max": 65536,
                    "step": 1,
                    "tooltip": "Maximum tokens for image embeddings. 0 = not set. Qwen4: 384 in the reference image benchmark.",
                }),
                "max_images": ("INT", {
                    "default": 10,
                    "min": 0,
                    "max": 1024,
                    "step": 1,
                    "tooltip": "Limit on the total number of incoming images.",
                }),
                "max_frames": ("INT", {
                    "default": 24,
                    "min": 0,
                    "max": 10240,
                    "step": 1,
                    "tooltip": "Limit on video frames. More frames require larger context.",
                }),
                "max_audios": ("INT", {
                    "default": 3,
                    "min": 0,
                    "max": 100,
                    "step": 1,
                    "tooltip": "Limit on the number of incoming audio clips.",
                }),
                "audio_sample_rate": ("INT", {
                    "default": 0,
                    "min": 0,
                    "max": 192000,
                    "step": 100,
                    "tooltip": "Target sampling frequency for audio resampling. 0 = not set.",
                }),
                "image_quality": ("INT", {
                    "default": 95,
                    "min": 1,
                    "max": 100,
                    "step": 1,
                    "tooltip": "JPEG quality (1-100) when encoding images to data URIs.",
                }),
                "frame_quality": ("INT", {
                    "default": 75,
                    "min": 1,
                    "max": 100,
                    "step": 1,
                    "tooltip": "JPEG quality (1-100) when encoding video frames to data URIs (image video mode only)",
                }),
                "video_mode": (["native", "images"], {
                    "default": "native",
                    "tooltip": "Video processing mode. \"native\": Video processing on the llama side (requires llama-cpp-python version 4.0.0 or higher);"
                    "uses ffmpeg for video encoding; preserves temporal sequence understanding but requires the model to support video." 
                    "\"images\": extracts frames and processes them as individual images."
                    "Use \"native\" for better temporal coherence, and \"images\" for compatibility with all models or if ffmpeg is missing from the system (not in PATH or the \"python_embeded\\Scripts\" folder).",
                }),
                "video_ffmpeg_bin_dir": ("STRING", {
                    "default": "",
                    "placeholder": "C:\\ffmpeg\\bin (optional)",
                    "tooltip": "Directory containing ffmpeg and ffprobe. Qwen4: needed for MP4/WebM/M4S video chat; empty uses PATH.",
                }),
                "video_fps_target": ("FLOAT", {
                    "default": 1.0,
                    "min": 0.1,
                    "max": 60.0,
                    "step": 0.1,
                    "tooltip": "Target frames per second for video encoding (native video mode only). Lower values (0.5-2.0) reduce the number of frames sent to the model, saving VRAM and processing time but potentially missing fast motion. Higher values (15.0-30.0) capture more detail for fast-paced content but increase VRAM usage significantly. Typical range: 1.0-5.0 FPS for most use cases.",
                }),
                "video_timestamp_interval_ms": ("INT", {
                    "default": 5000,
                    "min": 100,
                    "max": 60000,
                    "step": 100,
                    "tooltip": "Interval in milliseconds between timestamp markers injected into the video stream (native video mode only). Smaller values (1000-2000ms) provide finer temporal granularity for precise event localization but increase token count. Larger values (5000-10000ms) reduce overhead for long videos where exact timing is less critical. Set to 0 to disable timestamps entirely.",
                }),
                "video_no_soundtrack": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Qwen4: use video frames only, ignore the audio soundtrack.",
                }),
                "mmproj_batch_max_tokens": ("INT", {
                    "default": 1024,
                    "min": 0,
                    "max": 1048576,
                    "step": 1,
                    "tooltip": "Maximum batch size for the multimodal projector (mmproj). Multimodal tasks require more VRAM per token than standard text, so this value is typically lower than n_batch. Reduce if VRAM is insufficient (to 512 or 256) or increase for faster processing if memory allows.",
                }),
                "image_content_key": ("STRING", { 
                    "default": "image_url",
                    "tooltip": "Key used for image parts in the chat content array: "
                               "{'type': KEY, KEY: {...}}. "
                               "Standard OpenAI-compatible value is 'image_url'. "
                               "Some handlers expect 'image' instead — set it here if images are ignored.",
                }),
                "audio_content_key": ("STRING", {
                    "default": "input_audio",
                    "tooltip": "Key used for audio parts in the chat content array. "
                               "Standard OpenAI-compatible value is 'input_audio'. "
                               "Change only if your handler uses a different key.",
                }),
                "video_content_key": ("STRING", { 
                    "default": "video",
                    "tooltip": "Key used for native video parts in the chat content array. "
                               "No OpenAI standard exists; the llama.cpp generic MTMD handler uses 'video' "
                               "with a file path as the value.",
                }),

                # ==================================================
                # GROUP 9: SPECULATIVE DECODING
                # ==================================================
                "⚡ Speculative Decoding": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Show/hide group: speculative decoding parameters (requires llama-cpp-python >= 0.3.48).",
                }),
                "speculative_enabled": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Master switch to enable speculative decoding. Qwen4: external MTP can be combined with mmproj and media.",
                }),
                "speculative_type": (list(SPECULATIVE_TYPES.keys()), {
                    "default": "3=MTP (Multi-token Prediction)",
                    "tooltip": "Speculative algorithm type. 3=MTP (best for Qwen3), 4/5=DFlash/DSpark (requires external draft), 7/8=N-gram (no draft model needed, good for code/JSON). Qwen4: use 3=MTP with the external mtp-Q8_0.gguf draft.",
                }),
                "draft_n_max": ("INT", {
                    "default": 2,
                    "min": 0,
                    "max": 32,
                    "step": 1,
                    "tooltip": "Maximum number of draft tokens to generate per step. Recommended for llama: 2 for MTP, 7 for DFlash. Recommended for Basalt: 0 for auto",
                }),
                "draft_p_min": ("FLOAT", {
                    "default": 0.0,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.05,
                    "round": 0.01,
                    "tooltip": "Minimum probability threshold to accept a draft token. 0.0 = accept all.",
                }),
                "draft_model_path": ("STRING", {
                    "default": "",
                    "placeholder": "models/draft-model.gguf (optional)",
                    "tooltip": "Path to external draft GGUF model. Required for DFlash/DSpark. Leave empty for built-in MTP or N-gram. Qwen4: mtp-Q8_0.gguf (external MTP).",
                }),
                "draft_n_gpu_layers": ("INT", {
                    "default": -1,
                    "min": -2,
                    "max": 999,
                    "step": 1,
                    "tooltip": "Number of layers to offload for the external draft model. "
                               "-1 = 'auto': offload as many layers as fit in VRAM, considering the target model's "
                               "memory usage (adaptive, safe). "
                               "-2 = 'all': force-offload every layer to GPU regardless of VRAM pressure "
                               "(may cause OOM or slowdown on tight memory). "
                               "0 = keep all draft layers on CPU. "
                               "N > 0 = offload exactly N layers. "
                               "For most cases, -1 is the right choice. Use -2 only if you are sure the draft model "
                               "fully fits in VRAM and want to eliminate CPU fallback.",
                }),
                "draft_n_ubatch": ("INT", {
                    "default": 0,
                    "min": 0,
                    "max": 65536,
                    "step": 1,
                    "tooltip": "Physical micro-batch of the draft model. 0 = inherit the target n_ubatch. Qwen4: 128 works in the reference benchmark.",
                }),
                "draft_cpu_moe": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Keep all draft experts on CPU. Qwen4: keep False so the MTP experts stay on GPU.",
                }),
                "draft_n_cpu_moe": ("INT", {
                    "default": 0,
                    "min": 0,
                    "max": 128,
                    "step": 1,
                    "tooltip": "Number of draft layers whose experts stay on CPU. 0 = GPU. Qwen4: 0 is recommended.",
                }),
                "draft_backend_sampling": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Use backend vocabulary sampler for draft tokens. Recommended True for DFlash v1 and DSpark.",
                }),
                "ngram_size_n": ("INT", {
                    "default": 8,
                    "min": 0,
                    "max": 32,
                    "step": 1,
                    "tooltip": "[N-gram only] Size of the n-gram window (N). Recommended for Basalt: 0 for auto",
                }),
                "ngram_size_m": ("INT", {
                    "default": 16,
                    "min": 2,
                    "max": 64,
                    "step": 1,
                    "tooltip": "[N-gram only] Maximum length of the draft continuation (M).",
                }),
                "ngram_min_hits": ("INT", {
                    "default": 1,
                    "min": 1,
                    "max": 10,
                    "step": 1,
                    "tooltip": "[N-gram only] Minimum number of matching occurrences required to propose a draft.",
                }),
                "ngram_max_entries_per_key": ("INT", {
                    "default": 4,
                    "min": 1,
                    "max": 16,
                    "step": 1,
                    "tooltip": "[N-gram K4V only] Maximum cached continuations per n-gram key.",
                }),
                "ctx_checkpoints": ("INT", {
                    "default": 0,
                    "min": 0,
                    "max": 4096,
                    "step": 1,
                    "tooltip": "Max number of context checkpoints per slot (0 = disabled). Set to 16 if using N-gram speculative decoding (required for rollbacks). For standard 1-question-1-answer generation or MTP/DFlash methods, keep at 0 to save memory.",
                }),
                "checkpoint_on_device": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Store context checkpoints in VRAM (True) instead of RAM (False). Saves VRAM if False, but makes rollbacks slower. Only matters if 'ctx_checkpoints' (in Memory group) > 0.",
                }),

                # ==================================================
                # GROUP 10: EMBEDDINGS
                # ==================================================
                "🔢 Embeddings & TTS": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Show/hide group: embedding/TTS extraction mode (replaces text generation).",
                }),
                "extract_embedding": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Switch node to embedding mode. Uses LlamaEmbedding. Text output is replaced by a CONDITIONING tensor.",
                }),
                "pooling_type": (list(POOLING_TYPES.keys()), {
                    "default": "0=NONE",
                    "tooltip": "Pooling strategy for LlamaEmbedding. NONE = no pooling (per-token embeddings), MEAN = average pool, CLS = use [CLS] token, LAST = use last token.",
                }),
                "tokenizer_path": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "placeholder": "path/to/external/tokenizer (optional)",
                    "tooltip": "Path to external HuggingFace tokenizer. Overrides built-in llama.cpp tokenizer.",
                }),
                "embedding_scale": ("FLOAT", {
                    "default": 1.0,
                    "min": 0.1,
                    "max": 1000.0,
                    "step": 0.1,
                    "round": 0.01,
                    "tooltip": "Scalar multiplier applied to the output embedding vector. 1.0 = no scaling. Useful to match the magnitude expected by downstream models.",
                }),
                "convert_emb_to_cond": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Wrap the raw embedding into a ComfyUI CONDITIONING structure (hidden_states + attention_mask). Required for passing embeddings into SD/Flux conditioning slots.",
                }),
                #TTS
                "extract_tts": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Switch node to TTS (Text-to-Speech) mode. When enabled, the node generates audio from text instead of user_prompt text. Requires mmproj_path and a TTS-compatible model.",
                }),
                "mmproj_use_gpu": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Use GPU for mmproj (multimodal projector). Disable for CPU-only inference (slower but works without CUDA).",
                }),
                "mmproj_flash_attn": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Enable Flash Attention for mmproj (multimodal projector). Improves performance on supported GPUs. Disable if you encounter compatibility issues.",
                }),
                "language": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "tooltip": "Language code for TTS generation (zh, en, de, it, pt, es, ja, ko, fr, ru). Leave empty for auto-detection or model default. Note: model must support the specified language.",
                }),
                # ==================================================
                # GROUP 11: DEBUG / SYSTEM
                # ==================================================
                "🛠️ Debug, System & Advanced": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Show/hide group: logging, garbage collection, cache, and advanced settings.",
                }),
                "verbose": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Enables verbose logging from llama.cpp.",
                }),
                "debug": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Enables timing output for each stage to the console.",
                }),
                "debug_output": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Print the final LLM text output to console.",
                }),
                "debug_reasoning": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Print reasoning length, the </think> boundary and reasoning tokens to console.",
                }),
                "debug_native_log": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Raise llama.cpp log verbosity for this inference instead of using verbose=True.",
                }),
                "debug_log_filters": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "placeholder": "substring1,substring2",
                    "tooltip": "Comma-separated log filter substrings passed to llama_cpp._logger.set_log_filters.",
                }),
                "raw_output": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "If True, disables output.strip() (keeps leading/trailing whitespaces).",
                }),
                "streaming_mode": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Enables token streaming to allow interrupting generation via the ComfyUI 'Interrupt' button. Adds a negligible overhead (~1%), but guarantees you can manually stop long responses. Recommended if you often need to cancel generations.",
                }),
                "clearing_cache": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Clear cache to prevent execution freezing during heavy memory activity.",
                }),
                "force_gc_start": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Force garbage collection after memory clearing when unload_all_models is active.",
                }),
                "force_gc_unload": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Force garbage collection after deleting the LLM model.",
                }),
                "batch_limit": ("INT", {
                    "default": 10,
                    "min": 1,
                    "max": 1024,
                    "step": 1,
                    "tooltip": "Batch dispatch mode only (direct_clean_batch / keep_vram_batch). "
                               "Number of accumulated results to collect before flushing to Part B. "
                               "Higher = fewer Part B executions, but more RAM held in the accumulator. "
                               "Flush also happens on the last queued task regardless of this value.",
                }),
                "interrupt_mode": (["interrupt", "blocking"], {
                    "default": "interrupt",
                    "tooltip": "Batch dispatch mode only. How intermediate (accumulating) tasks stop downstream execution:\n"
                               "• interrupt — raises InterruptProcessingException; jobs show as interrupted in history.\n"
                               "• blocking — uses ExecutionBlocker; cleaner history, but requires ComfyUI ExecutionBlocker support.",
                }),
                "extra": ("STRING", {
                    "multiline": False,
                    "default": "",
                    "tooltip": "JSON dict of extra keys passed to the backend script.",
                }),
                # ==================================================
                # GROUP 12: SERVER OPTIONS Для llama-cpp-скрипта игнорируются.
                # ==================================================
                "🌐 Server Options": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Show/hide group: basalt server options.",
                }),
                "server_dir": ("STRING", {
                    "default": "",
                    "tooltip": "Basalt folder (contains serve/ and bin/). "
                               "Empty = auto-detect from custom_nodes/basalt, C:/AI/basalt, C:/basalt.",
                }),
                "server_python_exe": ("STRING", {
                    "default": "",
                    "tooltip": "Python interpreter to launch the Basalt server. "
                               "Empty = use the current interpreter (sys.executable).",
                }),
                "server_engine_bin": ("STRING", {
                    "default": "",
                    "tooltip": "Optional explicit path to basalt.exe (or basalt on Linux).\n"
                               "Empty = auto-detect <basalt_dir>/bin/basalt.exe.",
                }),
                "server_host": ("STRING", {
                    "default": "127.0.0.1",
                    "tooltip": "Bind host for the Basalt server.\n"
                               "• 127.0.0.1 — local only\n"
                               "• 0.0.0.0 — LAN access (web UI at http://<LAN-IP>:<port>/)",
                }),
                "server_port": ("INT", {
                    "default": 8080,
                    "min": 0,
                    "max": 65535,
                    "step": 1,
                    "tooltip": "Port for the Basalt server.\n"
                               "• 0 — auto-select a free port (changes on every restart)\n"
                               "• fixed (e.g. 8080) — stable URL for web UI / OpenAI API",
                }),
                "server_ready_timeout": ("INT", {
                    "default": 240,
                    "min": 30,
                    "max": 3600,
                    "step": 10,
                    "tooltip": "Seconds to wait for the Basalt server to become ready (model loaded).",
                }),
                "server_request_timeout": ("INT", {
                    "default": 30,
                    "min": 1,
                    "max": 600,
                    "step": 1,
                    "tooltip": "Timeout for short HTTP requests (/v1/models, /v1/load, /v1/unload), seconds.",
                }),
                "server_chat_timeout": ("INT", {
                    "default": 1800,
                    "min": 60,
                    "max": 7200,
                    "step": 60,
                    "tooltip": "Timeout for /v1/chat/completions generation, seconds.\n"
                               "Long thinking models may need >1800s on weak GPUs.",
                }),
                "server_unload_strategy": (["kill", "unload"], {
                    "default": "kill",
                    "tooltip": "Clean-mode unload behavior (unload_after_infer / direct_clean_batch):\n"
                               "• kill   — /v1/unload + terminate server (full VRAM cleanup, ~13s restart)\n"
                               "• unload — /v1/unload only, server stays alive (saves ~4.4s per cycle,\n"
                               "  but CUDA context + elastic KV may keep some VRAM reserved)",
                }),
                "server_extra_args": ("STRING", {
                    "default": "",
                    "tooltip": "Extra arguments for the Basalt server.\n"
                               "String (space-separated) or JSON list: [\"--arg1\", \"val\", \"--arg2\"].",
                }),
            },
            "optional": {
                "config_override": ("STRING", {
                    "multiline": True,
                    "default": None,
                    "forceInput": True,
                    "tooltip": "Stackable config override (JSON or plain text). Applied last, highest priority.",
                }),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("config", "diff_config")
    FUNCTION = "build_config"
    CATEGORY = CATEGORY_NAME
    OUTPUT_NODE = False

    # ------------------------------------------------------------------
    def build_config(
        self, 
        model_preset: str = "None",
        **kwargs
    ):
        """
        Build the final config dict from grouped widgets.

        Uses **kwargs because group header widget names contain
        spaces/emoji and are not valid Python identifiers.
        Header values are ignored in the final config.
        """

        # --------------------------------------------------------------
        # helpers to read widget values with defaults
        # --------------------------------------------------------------
        def g(name, default=None):
            return kwargs.get(name, default)

        def mode_int(name, modes, default_label):
            value = g(name, default_label)
            if isinstance(value, str):
                return modes.get(value, modes[default_label])
            if isinstance(value, bool):
                return int(value)
            if isinstance(value, int):
                return value
            return modes[default_label]

        # --------------------------------------------------------------
        # 1. base config
        # --------------------------------------------------------------
        config = { }

        # --------------------------------------------------------------
        # build local_params dict
        # --------------------------------------------------------------

        local_params = {
            # model / paths
            "model_path": g("model_path", ""),
            "mmproj_path": g("mmproj_path", ""),

            # memory / context
            "n_ctx": g("n_ctx", 8192),
            "n_batch": g("n_batch", 2048),
            "n_ubatch": g("n_ubatch", 512),
            "n_keep": g("n_keep", 256),
            "logits_all": g("logits_all", False),
            "offload_kqv": g("offload_kqv", True),
            "load_mode": mode_int("load_mode", LOAD_MODES, "-1=AUTO"),
            "lazy_mode": mode_int("lazy_mode", LAZY_MODES, "1=AUTO"),
            "pool_size": g("pool_size", 4194304),
            "swa_full": g("swa_full", False),
            "type_k": GGML_TYPES.get(g("type_k", "1=F16"), 1),
            "type_v": GGML_TYPES.get(g("type_v", "1=F16"), 1),

            # sampling
            "max_tokens": g("max_tokens", 2048),
            "temperature": g("temperature", 0.7),
            "top_p": g("top_p", 0.92),
            "min_p": g("min_p", 0.05),
            "top_k": g("top_k", 0),
            "repeat_penalty": g("repeat_penalty", 1.1),
            "presence_penalty": g("presence_penalty", 0.0),
            "frequency_penalty": g("frequency_penalty", 0.0),
            "words_to_ban": g("words_to_ban", ""),

            # gpu / offload / multi-gpu
            "n_gpu_layers": g("n_gpu_layers", -1),
            "n_cpu_moe": g("n_cpu_moe", 0),
            "cpu_moe": g("cpu_moe", False),
            "moe_cache_size": g("moe_cache_size", 0),
            "moe_cache_cpu_share": g("moe_cache_cpu_share", 0.0),
            "n_threads": g("n_threads", 8),
            "flash_attn_type": FLASH_ATTN_TYPES.get(g("flash_attn_type", "-1=AUTO"), -1),
            "split_mode": SPLIT_MODES.get(g("split_mode", "0=NONE"), 0),
            "main_gpu": g("main_gpu", 0),
            "cuda_device": g("cuda_device", ""),
            "tensor_split": g("tensor_split", ""),

            # chat format
            "chat_handler": g("chat_handler", "none"),
            #"chat_format": g("chat_format", "none"),
            "enable_thinking": g("enable_thinking", False),
            "reasoning_effort": g("reasoning_effort", "high"),
            "reasoning_effort_custom": g("reasoning_effort_custom", ""),
            "preserve_thinking": g("preserve_thinking", False),
            "reasoning_budget": g("reasoning_budget", -1),
            "reasoning_start_in_prompt": g("reasoning_start_in_prompt", False),
            "reasoning_start": g("reasoning_start", "<think>"),
            "reasoning_end": g("reasoning_end", "</think>"),
            "reasoning_budget_message": g("reasoning_budget_message", ""),
            "reasoning_start_max_tokens": g("reasoning_start_max_tokens", 32),
            "remove_thinking": g("remove_thinking", False),
            "answer_delimiter": g("answer_delimiter", ""),
            "reasoning_tokenizer_patch": g("reasoning_tokenizer_patch", True),
            "force_reasoning": g("force_reasoning", False),
            "system_prompt_default": g("system_prompt_default", ""),
            "system_preset_to_user_prompt": g("system_preset_to_user_prompt", False),
            "user_prompt_after_content": g("user_prompt_after_content", True),
            "add_vision_id": g("add_vision_id", "auto"),

            # templates 
            "raw_mode": g("raw_mode", False),
            "prompt_template": g("prompt_template", ""),
            "stop": g("stop", ""),

            # multimodal / media
            "force_mmproj": g("force_mmproj", False),
            "image_min_tokens": g("image_min_tokens", 0),
            "image_max_tokens": g("image_max_tokens", 0),
            "max_images": g("max_images", 10),
            "max_frames": g("max_frames", 24),
            "max_audios": g("max_audios", 3),
            "audio_sample_rate": g("audio_sample_rate", 0),
            "image_quality": g("image_quality", 95),
            "frame_quality": g("frame_quality", 75),
            "video_mode": g("video_mode", "native"),
            "video_fps_target": g("video_fps_target", 1.0),
            "video_timestamp_interval_ms": g("video_timestamp_interval_ms", 5000),
            "video_ffmpeg_bin_dir": g("video_ffmpeg_bin_dir", ""),
            "video_no_soundtrack": g("video_no_soundtrack", True),
            "mmproj_batch_max_tokens": g("mmproj_batch_max_tokens", 1024),
            "image_content_key": g("image_content_key", "image_url"),
            "audio_content_key": g("audio_content_key", "input_audio"),
            "video_content_key": g("video_content_key", "video"),

            # speculative decoding
            "speculative_enabled": g("speculative_enabled", False),
            "speculative_type": SPECULATIVE_TYPES.get(g("speculative_type", "3=MTP (Multi-token Prediction)"), 3),
            "ngram_size_n": g("ngram_size_n", 8),
            "ngram_size_m": g("ngram_size_m", 16),
            "draft_model_path": g("draft_model_path", ""),
            "draft_n_max": g("draft_n_max", 2),
            "draft_p_min": g("draft_p_min", 0.0),
            "draft_n_gpu_layers": g("draft_n_gpu_layers", -1),
            "draft_n_ubatch": g("draft_n_ubatch", 0),
            "draft_cpu_moe": g("draft_cpu_moe", False),
            "draft_n_cpu_moe": g("draft_n_cpu_moe", 0),
            "draft_backend_sampling": g("draft_backend_sampling", True),
            "ngram_min_hits": g("ngram_min_hits", 1),
            "ngram_max_entries_per_key": g("ngram_max_entries_per_key", 4),
            "ctx_checkpoints": g("ctx_checkpoints", 0),
            "checkpoint_on_device": g("checkpoint_on_device", False),

            # embeddings
            "extract_embedding": g("extract_embedding", False),
            "pooling_type": POOLING_TYPES.get(g("pooling_type", "0=NONE"), 0),
            "tokenizer_path": g("tokenizer_path", ""),
            "embedding_scale": g("embedding_scale", 1.0),
            "convert_emb_to_cond": g("convert_emb_to_cond", False),

            #TTS
            "extract_tts": g("extract_tts", False),
            "mmproj_use_gpu": g("mmproj_use_gpu", True),
            "mmproj_flash_attn": g("mmproj_flash_attn", True),
            "language": g("language", ""),

            # variables / ids
            "enable_variables": g("enable_variables", False),
            "add_image_id": g("add_image_id", ""),
            "add_frame_id": g("add_frame_id", ""),
            "add_audio_id": g("add_audio_id", ""),

            # debug / system
            "verbose": g("verbose", False),
            "debug": g("debug", True),
            "debug_output": g("debug_output", False),
            "debug_reasoning": g("debug_reasoning", False),
            "debug_native_log": g("debug_native_log", False),
            "debug_log_filters": g("debug_log_filters", ""),
            "clearing_cache": g("clearing_cache", True),
            "force_gc_start": g("force_gc_start", False),
            "force_gc_unload": g("force_gc_unload", False),
            "raw_output": g("raw_output", False),
            "streaming_mode": g("streaming_mode", True),
            "batch_limit": g("batch_limit", 10),
            "interrupt_mode": g("interrupt_mode", "interrupt"),

            "script": g("script", "qwen3vl_run.py") or "qwen3vl_run.py",

            "server_dir": g("server_dir", ""),
            "server_engine_bin": g("server_engine_bin", ""),
            "server_python_exe": g("server_python_exe", ""),
            "server_host": g("server_host", "127.0.0.1"),
            "server_port": g("server_port", 8080),
            "basalt_kv": g("basalt_kv", "auto"),
            "basalt_vision": g("basalt_vision", "dynamic"),
            "server_ready_timeout": g("server_ready_timeout", 240),
            "server_request_timeout": g("server_request_timeout", 30),
            "server_chat_timeout": g("server_chat_timeout", 1800),
            "server_extra_args": g("server_extra_args", ""),
            "server_unload_strategy": g("server_unload_strategy", "kill"),

            "ram_reserve_mib": g("ram_reserve_mib", 2048),
            "vram_reserve_mib": g("vram_reserve_mib", -1),
            "stall_seconds": g("stall_seconds", 120),

        }

        # --------------------------------------------------------------
        # apply local params (skip None)
        # --------------------------------------------------------------
        for k, v in local_params.items():
            if v is not None:
                config[k] = v

        # --------------------------------------------------------------
        # build diff_config — только параметры, отличающиеся от дефолта
        # --------------------------------------------------------------
        diff_config = {}
        for k, v in local_params.items():
            if k not in _ADVANCED_DEFAULTS:
                continue
            default_v = _ADVANCED_DEFAULTS[k]
            
            # Для float — учитываем погрешность округления виджетов
            if isinstance(v, float) and isinstance(default_v, float):
                if abs(v - default_v) > 1e-6:
                    diff_config[k] = v
            elif v != default_v:
                diff_config[k] = v

        # --------------------------------------------------------------
        # apply extra passthrough
        # --------------------------------------------------------------
        extra_dict = _parse_extra(g("extra", ""))
        if extra_dict:
            config.update(extra_dict)
            diff_config.update(extra_dict)

        # --------------------------------------------------------------
        # apply stacked config_override (highest priority)
        # --------------------------------------------------------------
        config_override = kwargs.get("config_override", None)
        if config_override:
            override_dict = None

            if isinstance(config_override, dict):
                override_dict = config_override
            else:
                s = str(config_override).strip()
                if s:
                    try:
                        override_dict = config_override_repair(s)
                    except Exception as e:
                        raise ValueError(f"Failed to parse config_override: {e}")

            if override_dict:
                override_dict = old_names_patch(override_dict)
                config.update(override_dict)
                diff_config.update(override_dict)

        #return (config, diff_config)
        return (
            json.dumps(config, indent=4, ensure_ascii=False),
            json.dumps(diff_config, indent=4, ensure_ascii=False)
        )


class Qwen3VL_PromptPresetConfig:
    """
    Node for managing System Prompt and User Prompt Template presets.
    """
    @classmethod
    def INPUT_TYPES(s):
        try:
            system_presets = load_unbanned_section('_system_prompts')
            system_prompts_names = ["None"] + list(system_presets.keys())
        except Exception:
            system_prompts_names = ["None"]
            
        return {
            "required": {
                "system_preset": (system_prompts_names, {
                    "default": system_prompts_names[0],
                    "tooltip": "Select a prompt preset to load",
                }),
                "📝 System Prompt": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Show/hide System Prompt group",
                }),
                "system_prompt": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "tooltip": "Main system prompt. Will be combined with system_prompt_opt if provided.",
                }),
                "📝 User Prompt Template": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Show/hide User Prompt Template group",
                }),
                "user_prompt_template": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "placeholder": "{user_prompt}",
                    "tooltip": "Template for user prompt. Can use {variables}. Will be combined with user_prompt_opt.",
                }),
            }
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("system_prompt", "user_prompt_template")
    FUNCTION = "build_prompts"
    CATEGORY = CATEGORY_NAME
    OUTPUT_NODE = False

    def build_prompts(self, system_preset, **kwargs):    
        # Берем текущие значения виджетов
        widget_sys = kwargs.get("system_prompt", "").strip()
        widget_usr = kwargs.get("user_prompt_template", "").strip()
    
        return (widget_sys, widget_usr)

# ------------------------------------------------------------------
# СЕРВЕР ДЛЯ JS ЧАСТИ
# ЭНДПОИНТЫ ПРЕСЕТОВ
# ------------------------------------------------------------------

def get_preset_value(section_name: str, name: str) -> Optional[Any]:
    """Возвращает значение пресета."""
    raw = load_cached_section(section_name)
    val = raw.get(name)
    return None if val == "BANNED" else val

def _read_user_file() -> Dict:
    """Читает пользовательский файл. Возвращает {} при отсутствии или ошибке."""
    if not _user_config_file or not os.path.exists(_user_config_file):
        return {}
    try:
        with open(_user_config_file, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"[SimpleQwenVL] Warning: Failed to read user config file '{_user_config_file}': {e}")
        return {}

def _write_user_file(data: Dict) -> None:
    """Записывает словарь в пользовательский файл."""
    if not _user_config_file:
        raise RuntimeError("User config file path is not set")
    try:
        os.makedirs(os.path.dirname(_user_config_file), exist_ok=True)
        with open(_user_config_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    except Exception as e:
        print(f"[SimpleQwenVL] ERROR: Failed to write user config file: {e}")
        raise

def _get_sections(preset_type: str) -> List[str]:
    """Возвращает список секций в зависимости от типа пресета."""
    if preset_type == "prompt":
        return ["_system_prompts", "_user_prompt_template"]
    return ["_model_presets"]

def _get_primary_section(preset_type: str) -> str:
    """Возвращает основную секцию для получения списка имен."""
    return _get_sections(preset_type)[0]

def _split_preset_path(name: str) -> List[str]:
    """Разбивает полное имя пресета на сегменты."""
    parts = [p.strip() for p in str(name or "").replace("\\", "/").split("/")]
    return [p for p in parts if p]

def _normalize_preset_path(name: str, allow_none: bool = True) -> str:
    """Проверяет и нормализует имя пресета вида 'Folder/Sub/Name'."""
    s = str(name or "").strip()
    if allow_none and s == "None":
        return s
    parts = _split_preset_path(s)
    if not parts or any(p in (".", "..") for p in parts):
        raise ValueError(f"Invalid preset path: {name}")
    return "/".join(parts)

def _normalize_folder_path(path: str) -> str:
    """Проверяет и нормализует путь папки."""
    parts = _split_preset_path(path)
    if not parts or any(p in (".", "..") for p in parts):
        raise ValueError(f"Invalid folder path: {path}")
    return "/".join(parts)

def _format_preset_names(merged_dict: dict, preset_type: str) -> list:
    """Группирует промпты по папкам, модели сортирует по алфавиту."""
    keys = [key for key in merged_dict if key != "None"]
    if preset_type == "model":
        keys = sorted(keys)
    else:
        groups = {}
        for key in keys:
            parent = "/".join(_split_preset_path(key)[:-1])
            groups.setdefault(parent, []).append(key)
        keys = []
        for parent in sorted(groups):
            keys.extend(groups[parent])
    return ["None"] + keys

def _build_preset_tree(preset_type: str) -> Dict:
    """Возвращает плоский список пресетов и список папок для менеджера."""
    section = _get_primary_section(preset_type)
    names = [n for n in _format_preset_names(load_unbanned_section(section), preset_type) if n != "None"]

    folders = set()
    user_folders = _read_user_file().get("_prompt_folders", {})
    for path in user_folders.keys():
        parts = _split_preset_path(path)
        for i in range(1, len(parts) + 1):
            folders.add("/".join(parts[:i]))
    for name in names:
        parts = _split_preset_path(name)[:-1]
        for i in range(1, len(parts) + 1):
            folders.add("/".join(parts[:i]))

    folder_items = []
    for path in sorted(folders):
        folder_items.append({
            "path": path,
            "parent": path.rsplit("/", 1)[0] if "/" in path else "",
            "depth": path.count("/"),
        })

    result = {"presets": ["None"] + names, "folders": folder_items}
    if preset_type == "prompt":
        system = load_unbanned_section("_system_prompts")
        user = load_unbanned_section("_user_prompt_template")
        sizes = {}
        previews = {}
        for name in names:
            text = f"{system.get(name, '') or ''}\n{user.get(name, '') or ''}".strip()
            sizes[name] = len(text)
            previews[name] = text[:160]
        result["sizes"] = sizes
        result["previews"] = previews
    return result

def _save_unified_preset(name: str, section_values: Dict[str, Any]) -> None:
    """Явно сохраняет значения в указанные секции."""
    if not _user_config_file:
        raise RuntimeError("User config file path is not set")
    
    # _read_user_file уже безопасно вернет {}, если файла нет или он битый
    user_data = _read_user_file()
    
    for section, value in section_values.items():
        if section not in user_data:
            user_data[section] = {}
        user_data[section][name] = value  # Перезаписываем или создаем
        
    _write_user_file(user_data)
    invalidate_cache()

def _delete_unified_preset(name: str, section_names: List[str], main_file: Optional[str] = None) -> bool:
    """Удаляет пресет или ставит BANNED, если он есть в main файле."""
    if not _user_config_file or not os.path.exists(_user_config_file):
        return False

    is_in_main = False
    if main_file and os.path.exists(main_file):
        try:
            with open(main_file, 'r', encoding='utf-8') as f:
                main_data = json.load(f)
            for sec in section_names:
                if name in main_data.get(sec, {}):
                    is_in_main = True
                    break
        except Exception:
            pass

    user_data = _read_user_file()
    modified = False

    if is_in_main:
        for sec in section_names:
            if sec not in user_data:
                user_data[sec] = {}
            user_data[sec][name] = "BANNED"
        modified = True
    else:
        for sec in section_names:
            if sec in user_data and name in user_data[sec]:
                del user_data[sec][name]
                modified = True

    if modified:
        _write_user_file(user_data)
        invalidate_cache()
        return True
    return False

@PromptServer.instance.routes.get("/simpleqwenvl/presets/list")
async def list_presets(request):
    preset_type = request.query.get("type", "model")
    section = _get_primary_section(preset_type)
    try:
        merged = load_unbanned_section(section)
        names = _format_preset_names(merged, preset_type)
    except Exception:
        names = ["None"]
    return web.json_response({"presets": names})

@PromptServer.instance.routes.get("/simpleqwenvl/presets/tree")
async def tree_presets(request):
    preset_type = request.query.get("type", "prompt")
    try:
        return web.json_response(_build_preset_tree(preset_type))
    except Exception as e:
        print(f"[SimpleQwenVL] Preset tree error: {e}")
        return web.json_response({"presets": ["None"], "folders": []}, status=500)

@PromptServer.instance.routes.get("/simpleqwenvl/presets/search")
async def search_presets(request):
    query = request.query.get("q", "").strip().lower()
    preset_type = request.query.get("type", "prompt")
    try:
        section = _get_primary_section(preset_type)
        names = [n for n in _format_preset_names(load_unbanned_section(section), preset_type) if n != "None"]
        if not query:
            return web.json_response({"names": names})

        system = load_unbanned_section("_system_prompts") if preset_type == "prompt" else {}
        user = load_unbanned_section("_user_prompt_template") if preset_type == "prompt" else {}
        matched = []
        for name in names:
            haystack = name.lower()
            if preset_type == "prompt":
                haystack += "\n" + str(system.get(name, "") or "") + "\n" + str(user.get(name, "") or "")
            if query in haystack.lower():
                matched.append(name)
        return web.json_response({"names": matched})
    except Exception as e:
        print(f"[SimpleQwenVL] Preset search error: {e}")
        return web.json_response({"names": []}, status=500)

@PromptServer.instance.routes.get("/simpleqwenvl/presets/get")
async def get_preset(request):
    name = request.query.get("name", "")
    preset_type = request.query.get("type", "model")
    sections = _get_sections(preset_type)
    
    config = {}
    try:
        if preset_type == "prompt":
            config["system_prompt"] = get_preset_value(sections[0], name) or ""
            config["user_prompt_template"] = get_preset_value(sections[1], name) or ""
        else:
            config = get_preset_value(sections[0], name) or {}
    except Exception:
        pass
        
    return web.json_response({"name": name, "config": config})

@PromptServer.instance.routes.post("/simpleqwenvl/presets/save")
async def save_preset_endpoint(request):
    try:
        data = await request.json()
        preset_type = data.get("type", "model")
        config = data.get("config", {})

        try:
            name = _normalize_preset_path(data.get("name", ""), allow_none=False)
        except ValueError as e:
            return web.json_response({"error": str(e)}, status=400)

        # ЯВНОЕ сопоставление: что и куда сохранять
        if preset_type == "prompt":
            values_to_save = {
                "_system_prompts": config.get("system_prompt", ""),
                "_user_prompt_template": config.get("user_prompt_template", "")
            }
        else:
            values_to_save = {
                "_model_presets": config
            }

        _save_unified_preset(name, values_to_save)

        merged = load_unbanned_section(_get_primary_section(preset_type))
        names = _format_preset_names(merged, preset_type)
        return web.json_response({"success": True, "presets": names})
    except Exception as e:
        print(f"[SimpleQwenVL] Save preset error: {e}")
        return web.json_response({"error": str(e)}, status=500)

@PromptServer.instance.routes.post("/simpleqwenvl/presets/delete")
async def delete_preset_endpoint(request):
    try:
        data = await request.json()
        preset_type = data.get("type", "model")

        try:
            name = _normalize_preset_path(data.get("name", ""), allow_none=False)
        except ValueError as e:
            return web.json_response({"error": str(e)}, status=400)

        sections = _get_sections(preset_type)
        main_file = get_config_files().get('main')
        
        deleted = _delete_unified_preset(name, sections, main_file)
        if not deleted:
            return web.json_response({"error": "Preset not found or already deleted"}, status=404)

        merged = load_unbanned_section(_get_primary_section(preset_type))
        names = _format_preset_names(merged, preset_type)
        return web.json_response({"success": True, "presets": names})
    except Exception as e:
        print(f"[SimpleQwenVL] Delete preset error: {e}")
        return web.json_response({"error": str(e)}, status=500)

@PromptServer.instance.routes.post("/simpleqwenvl/presets/rename")
async def rename_preset_endpoint(request):
    try:
        data = await request.json()
        preset_type = data.get("type", "model")
        config = data.get("config", {})

        try:
            old_name = _normalize_preset_path(data.get("old_name", ""), allow_none=False)
            new_name = _normalize_preset_path(data.get("new_name", ""), allow_none=False)
        except ValueError as e:
            return web.json_response({"error": str(e)}, status=400)

        if old_name == new_name:
            merged = load_unbanned_section(_get_primary_section(preset_type))
            names = _format_preset_names(merged, preset_type)
            return web.json_response({"success": True, "presets": names})

        sections = _get_sections(preset_type)
        main_file = get_config_files().get('main')
        
        # Проверяем, не занято ли новое имя
        for sec in sections:
            existing = get_preset_value(sec, new_name)
            if existing is not None:
                return web.json_response({"error": f"Preset '{new_name}' already exists"}, status=409)

        # 1. Удаляем старый (или баним)
        _delete_unified_preset(old_name, sections, main_file)

        # 2. Сохраняем новый с теми же данными
        if preset_type == "prompt":
            values_to_save = {
                "_system_prompts": config.get("system_prompt", ""),
                "_user_prompt_template": config.get("user_prompt_template", "")
            }
        else:
            values_to_save = {
                "_model_presets": config
            }
        
        _save_unified_preset(new_name, values_to_save)

        merged = load_unbanned_section(_get_primary_section(preset_type))
        names = _format_preset_names(merged, preset_type)
        return web.json_response({"success": True, "presets": names})
    except Exception as e:
        print(f"[SimpleQwenVL] Rename preset error: {e}")
        return web.json_response({"error": str(e)}, status=500)

def _add_parent_folders(folders: Dict, path: str) -> None:
    """Создаёт недостающие родительские папки для пути."""
    parts = _split_preset_path(path)
    for i in range(1, len(parts)):
        folders.setdefault("/".join(parts[:i]), {})

def _preset_names_in_user_file(user_data: Dict) -> List[str]:
    names = []
    for sec in _get_sections("prompt"):
        names.extend(user_data.get(sec, {}).keys())
    return names

@PromptServer.instance.routes.post("/simpleqwenvl/presets/folder/create")
async def create_preset_folder_endpoint(request):
    try:
        data = await request.json()
        try:
            path = _normalize_folder_path(data.get("path", ""))
        except ValueError as e:
            return web.json_response({"error": str(e)}, status=400)

        user_data = _read_user_file()
        folders = user_data.setdefault("_prompt_folders", {})
        if path in folders:
            return web.json_response({"error": f"Folder '{path}' already exists"}, status=409)

        _add_parent_folders(folders, path)
        folders[path] = {}
        _write_user_file(user_data)
        invalidate_cache()
        return web.json_response({"success": True, **_build_preset_tree("prompt")})
    except Exception as e:
        print(f"[SimpleQwenVL] Create folder error: {e}")
        return web.json_response({"error": str(e)}, status=500)

@PromptServer.instance.routes.post("/simpleqwenvl/presets/folder/rename")
async def rename_preset_folder_endpoint(request):
    try:
        data = await request.json()
        try:
            old_path = _normalize_folder_path(data.get("old_path", ""))
            new_path = _normalize_folder_path(data.get("new_path", ""))
        except ValueError as e:
            return web.json_response({"error": str(e)}, status=400)

        if old_path == new_path:
            return web.json_response({"success": True, **_build_preset_tree("prompt")})

        user_data = _read_user_file()
        folders = user_data.setdefault("_prompt_folders", {})
        if not any(p == old_path or p.startswith(old_path + "/") for p in folders) and \
           not any(n.startswith(old_path + "/") for n in _preset_names_in_user_file(user_data)):
            return web.json_response({"error": f"Folder '{old_path}' not found"}, status=404)
        if any(p == new_path or p.startswith(new_path + "/") for p in folders) or \
           any(n.startswith(new_path + "/") for n in _preset_names_in_user_file(user_data)):
            return web.json_response({"error": f"Folder '{new_path}' already exists"}, status=409)

        prefix = old_path + "/"
        updated_folders = {}
        for path, value in folders.items():
            if path == old_path or path.startswith(prefix):
                path = new_path + path[len(old_path):]
            updated_folders[path] = value
        _add_parent_folders(updated_folders, new_path)
        user_data["_prompt_folders"] = updated_folders

        for sec in _get_sections("prompt"):
            section = user_data.get(sec, {})
            updated_section = {}
            for name, value in section.items():
                normalized = "/".join(_split_preset_path(name))
                if normalized.startswith(prefix):
                    name = new_path + normalized[len(old_path):]
                updated_section[name] = value
            user_data[sec] = updated_section

        _write_user_file(user_data)
        invalidate_cache()
        return web.json_response({"success": True, **_build_preset_tree("prompt")})
    except Exception as e:
        print(f"[SimpleQwenVL] Rename folder error: {e}")
        return web.json_response({"error": str(e)}, status=500)

@PromptServer.instance.routes.post("/simpleqwenvl/presets/folder/delete")
async def delete_preset_folder_endpoint(request):
    try:
        data = await request.json()
        try:
            path = _normalize_folder_path(data.get("path", ""))
        except ValueError as e:
            return web.json_response({"error": str(e)}, status=400)

        mode = data.get("mode", "empty")
        if mode not in ("empty", "cascade", "move_to_root"):
            return web.json_response({"error": f"Unknown delete mode: {mode}"}, status=400)

        user_data = _read_user_file()
        folders = user_data.get("_prompt_folders", {})
        if path not in folders:
            return web.json_response({"error": f"Folder '{path}' not found"}, status=404)

        prefix = path + "/"
        sections = _get_sections("prompt")
        child_folders = [p for p in folders if p.startswith(prefix)]
        child_presets = {}
        for sec in sections:
            for name, value in user_data.get(sec, {}).items():
                normalized = "/".join(_split_preset_path(name))
                if normalized.startswith(prefix):
                    child_presets.setdefault(normalized, {})[sec] = value

        moved = []
        skipped = []
        if mode == "empty":
            if child_folders or child_presets:
                return web.json_response({"error": "Folder is not empty"}, status=409)
        elif mode == "move_to_root":
            for name, values in child_presets.items():
                leaf = name.rsplit("/", 1)[-1]
                if leaf == "None":
                    skipped.append(name)
                    continue
                conflict = False
                for sec in sections:
                    for key, value in user_data.get(sec, {}).items():
                        if "/".join(_split_preset_path(key)) == leaf and value != "BANNED":
                            conflict = True
                            break
                    if conflict:
                        break
                if conflict:
                    skipped.append(name)
                    continue
                for sec, value in values.items():
                    user_data.setdefault(sec, {})[leaf] = value
                moved.append(name)

        for sec in sections:
            section = user_data.get(sec, {})
            for name in list(section):
                if "/".join(_split_preset_path(name)).startswith(prefix):
                    del section[name]
        for subfolder in child_folders:
            del folders[subfolder]
        del folders[path]

        _write_user_file(user_data)
        invalidate_cache()
        response = {
            "success": True,
            "mode": mode,
            "deleted_presets": sorted(child_presets),
            "moved": sorted(moved),
            "skipped": sorted(skipped),
        }
        response.update(_build_preset_tree("prompt"))
        return web.json_response(response)
    except Exception as e:
        print(f"[SimpleQwenVL] Delete folder error: {e}")
        return web.json_response({"error": str(e)}, status=500)

# ------------------------------------------------------------------
# Заглушка open_file_dialog для не-Windows систем
# ------------------------------------------------------------------
def open_file_dialog(title="Select File", initial_dir="", filter_str=None):
    print("[SimpleQwenVL] File dialog is only supported on Windows.")
    return None

if os.name == 'nt':
    import ctypes

    class OPENFILENAME(ctypes.Structure):
        _fields_ = [
            ("lStructSize", ctypes.c_ulong),
            ("hwndOwner", ctypes.c_void_p),
            ("hInstance", ctypes.c_void_p),
            ("lpstrFilter", ctypes.c_wchar_p),
            ("lpstrCustomFilter", ctypes.c_wchar_p),
            ("nMaxCustFilter", ctypes.c_ulong),
            ("nFilterIndex", ctypes.c_ulong),
            ("lpstrFile", ctypes.c_wchar_p),
            ("nMaxFile", ctypes.c_ulong),
            ("lpstrFileTitle", ctypes.c_wchar_p),
            ("nMaxFileTitle", ctypes.c_ulong),
            ("lpstrInitialDir", ctypes.c_wchar_p),
            ("lpstrTitle", ctypes.c_wchar_p),
            ("Flags", ctypes.c_ulong),
            ("nFileOffset", ctypes.c_ushort),
            ("nFileExtension", ctypes.c_ushort),
            ("lpstrDefExt", ctypes.c_wchar_p),
            ("lCustData", ctypes.c_long),
            ("lpfnHook", ctypes.c_void_p),
            ("lpTemplateName", ctypes.c_wchar_p),
        ]

    def open_file_dialog(title="Select File", initial_dir="", filter_str=None):
        if filter_str is None:
            filter_str = "All Files\0*.*\0\0"

        path_buffer = ctypes.create_unicode_buffer(32767)

        ofn = OPENFILENAME()
        ofn.lStructSize = ctypes.sizeof(OPENFILENAME)
        ofn.hwndOwner = ctypes.windll.user32.GetForegroundWindow()
        ofn.lpstrFilter = filter_str
        ofn.lpstrFile = ctypes.cast(path_buffer, ctypes.c_wchar_p)
        ofn.nMaxFile = 32767
        ofn.lpstrInitialDir = initial_dir if initial_dir else None
        ofn.lpstrTitle = title
        # OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR
        ofn.Flags = 0x00080000 | 0x00000008 | 0x00000200

        if ctypes.windll.comdlg32.GetOpenFileNameW(ctypes.byref(ofn)):
            return path_buffer.value
        return None


@PromptServer.instance.routes.get("/simpleqwenvl/open_file_dialog")
async def open_file_dialog_endpoint(request):
    """
    Открывает Windows-диалог выбора файла.
    kind=model  -> выбор GGUF модели
    kind=mmproj -> выбор mmproj GGUF
    """
    kind = request.query.get("kind", "model")

    if kind == "mmproj":
        title = "Select MMProj GGUF File"
    else:
        title = "Select Model GGUF File"

    # Фильтр: GGUF + все файлы. Обязательно двойной \0 в конце.
    filter_str = (
        "GGUF Files\0*.gguf\0"
        "All Files\0*.*\0\0"
    )

    try:
        file_path = open_file_dialog(title=title, filter_str=filter_str)

        if file_path:
            print(f"[SimpleQwenVL] File selected ({kind}): {file_path}")
            return web.json_response({"path": file_path})
        else:
            print(f"[SimpleQwenVL] File selection cancelled ({kind})")
            return web.json_response({"path": None})

    except Exception as e:
        print(f"[SimpleQwenVL] File selection error ({kind}): {e}")
        return web.json_response({"path": None, "error": str(e)})

# ------------------------------------------------------------------
# Старый конфигуратор (legacy)
# ------------------------------------------------------------------

GGML_TYPES_OLD = {
    "F32": 0,
    "F16": 1,
    "Q4_0": 2,
    "Q4_1": 3,
    "Q5_0": 6,
    "Q5_1": 7,
    "Q8_0": 8,
    "Q8_1": 9,
    "Q2_K": 10,
    "Q3_K": 11,
    "Q4_K": 12,
    "Q5_K": 13,
    "Q6_K": 14,
    "Q8_K": 15,
    "IQ2_XXS": 16,
    "IQ2_XS": 17,
    "IQ3_XXS": 18,
    "IQ1_S": 19,
    "IQ4_NL": 20,
    "IQ3_S": 21,
    "IQ2_S": 22,
    "IQ4_XS": 23,
    "I8": 24,
    "I16": 25,
    "I32": 26,
    "I64": 27,
    "F64": 28,
    "IQ1_M": 29,
    "BF16": 30,
    "TQ1_0": 34,
    "TQ2_0": 35,
    "MXFP4": 39,
    "NVFP4": 40,
    "Q1_0": 41,
}

class Qwen3VL_ModelConfig:

    #Model Configuration Node

    @classmethod
    def INPUT_TYPES(s):
        return {
            "optional": {
                "config_override": ("STRING", {"multiline": True, "default": None, "forceInput": True}),  # Вход для стака конфигов
            },
            "required": {
                # === КРИТИЧЕСКИЕ: Пути ===
                "model_path": ("STRING", {
                    "default": "", 
                    "placeholder": "models/Qwen3-VL.gguf",
                    "tooltip": "Path to GGUF model file (relative to custom_nodes dir)"
                }),
                "mmproj_path": ("STRING", {
                    "default": "", 
                    "placeholder": "models/mmproj.gguf (optional)",
                    "tooltip": "Path to multimodal projector (required for vision)"
                }),
                
                # === КРИТИЧЕСКИЕ: Память/Контекст/Оптимизация ===
                "n_ctx": ("INT", {
                    "default": 8192, "min": 512, "max": 1048576, "step": 512,
                    "tooltip": "Context size: image_tokens + input_tokens + output_tokens <= n_ctx"
                }),
                "n_batch": ("INT", {
                    "default": 2048, "min": 32, "max": 8192, "step": 32,
                    "tooltip": "Prompt processing batch. Lower = less VRAM, higher = faster."
                }),
                "n_ubatch": ("INT", {
                    "default": 512, "min": 32, "max": 8192, "step": 32,
                    "tooltip": "Micro-batch size for advanced memory management."
                }),
                "n_gpu_layers": ("INT", {
                    "default": -1, "min": -1, "max": 256, "step": 1,
                    "tooltip": "Layers to GPU: -1=all, 0=CPU only. Reduce if OOM."
                }),               
                "n_cpu_moe": ("INT", {
                    "default": 0, "min": 0, "max": 128, "step": 1,
                    "tooltip": "MoE experts on CPU (VRAM saver). 0 = all on GPU."
                }),
                "n_threads": ("INT", {
                    "default": 8, "min": 1, "max": 64, "step": 1,
                    "tooltip": "CPU threads for inference. Match physical cores."
                }),
                "use_mmap": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Memory mapping. set True if faster model loading."
                }),
                "use_mlock": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Lock model in RAM (prevent swap). Uses more RAM."
                }),
                "offload_kqv": ("BOOLEAN", {
                    "default": True, 
                    "tooltip": "Offload KV Cache to GPU. Turn OFF to save VRAM (will be slower)."
                }),
                
                # === КРИТИЧЕСКИЕ: Мультимодаль ===
                "chat_handler": (CHAT_HANDLERS, {
                    "default": "none",
                    "tooltip": "Chat template for multimodal models."
                }),
                "chat_format": (CHAT_FORMATS, {
                    "default": "none",
                    "tooltip": "Chat format for text-only models."
                }),
                "force_mmproj": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Force load mmproj even without images (preserves template for enable_thinking)."
                }),
                "enable_thinking": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Enable thinking/reasoning process (for Gemma, Qwen, MiniCPM, GLM, etc.)"
                }),
                
                # === ОПЦИОНАЛЬНЫЕ: Отладка ===
                "verbose": ("BOOLEAN", {"default": False, "tooltip": "Verbose llama.cpp logging"}),
                "debug": ("BOOLEAN", {"default": True, "tooltip": "Output timing info to console"}),

                "type_k": (list(GGML_TYPES_OLD.keys()), {"default": "F16"}),
                "type_v": (list(GGML_TYPES_OLD.keys()), {"default": "F16"}),
            }
        }
    
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("config",)
    FUNCTION = "build_config"
    CATEGORY = CATEGORY_NAME
    OUTPUT_NODE = False
    
    def build_config(self, 
                     model_path: str = "",
                     mmproj_path: str = "",
                     n_ctx: int = 8192,
                     n_batch: int = 512,
                     n_ubatch: int = 512,
                     n_gpu_layers: int = -1,
                     n_cpu_moe: int = 0,
                     n_threads: int = 8,
                     use_mmap: bool = False,
                     use_mlock: bool = False,
                     offload_kqv: bool = True,
                     chat_handler: str = "none",
                     chat_format: str = "none",
                     force_mmproj: bool = True,
                     enable_thinking: bool = False,
                     verbose: bool = False,
                     debug: bool = True,
                     config_override: str = None,
                     type_k = "F16",
                     type_v = "F16"):
        
        # 1. Базовый конфиг 
        config = {
            "script": "qwen3vl_run.py",  
        }
      
        # 2. Собираем только НЕ-пустые значения из текущей ноды
        local_params = {
            "model_path": model_path if model_path != "" else None,
            "mmproj_path": mmproj_path if mmproj_path != "" else None,
            "n_ctx": n_ctx,
            "n_gpu_layers": n_gpu_layers,
            "n_threads": n_threads,
            "n_batch": n_batch,
            "n_ubatch": n_ubatch,
            "use_mmap": use_mmap,
            "use_mlock": use_mlock,
            "offload_kqv": offload_kqv,
            "n_cpu_moe": n_cpu_moe,
            "chat_handler": chat_handler if chat_handler != "none" else None,
            "chat_format": chat_format if chat_format != "none" else None,
            "enable_thinking": enable_thinking,
            "force_mmproj": force_mmproj,
            "verbose": verbose,
            "debug": debug,
            "type_k": GGML_TYPES_OLD[type_k] if type_k != "F16" else None,
            "type_v": GGML_TYPES_OLD[type_v] if type_v != "F16" else None,
        }
        
        # 3. Применяем фильтрованный локальный конфиг (None = не перезаписывать)
        for k, v in local_params.items():
            if v is not None:
                config[k] = v

        # 4. Применяем config_override
        if config_override and str(config_override).strip():
            try:
                override_dict = config_override_repair(str(config_override))
                config.update(old_names_patch(override_dict))
            except Exception as e:
                raise ValueError(e)      
        
        return (config,)

class Qwen3VL_SamplingConfig:

    #Sampling Configuration Node 
    
    @classmethod
    def INPUT_TYPES(s):
        return {
            "optional": {
                "config_override": ("STRING", {"multiline": True, "default": None, "forceInput": True}),
            },
            "required": {
                # === КРИТИЧЕСКИЕ: Лимиты ===
                "max_tokens": ("INT", {
                    "default": 2048, "min": 16, "max": 32768, "step": 16,
                    "tooltip": "Maximum number of tokens to generate. Thinking models usually need more.",
                }),

                # === КРИТИЧЕСКИЕ: Сэмплинг ===
                "temperature": ("FLOAT", {
                    "default": 0.7, "min": 0.0, "max": 2.0, "step": 0.05, "round": 0.01,
                    "tooltip": "0.1=focused, 0.7=balanced, 1.2+=creative. Lower = more deterministic."
                }),
                "top_p": ("FLOAT", {
                    "default": 0.92, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Nucleus sampling: cumulative probability cutoff. Lower = more focused."
                }),
                "min_p": ("FLOAT", {
                    "default": 0.05, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Cut off tokens with prob < min_p * (top_token_prob). Great for reducing garbage."
                }),
                "top_k": ("INT", {
                    "default": 0, "min": 0, "max": 500, "step": 1,
                    "tooltip": "Limit to top-K tokens. 0 = disabled. Good for strict output."
                }),
                
                # === КРИТИЧЕСКИЕ: Пенальти ===
                "repeat_penalty": ("FLOAT", {
                    "default": 1.1, "min": 1.0, "max": 2.0, "step": 0.05,
                    "tooltip": "Penalty for repeating tokens. >1.0 discourages loops."
                }),
                "presence_penalty": ("FLOAT", {
                    "default": 0.0, "min": -2.0, "max": 2.0, "step": 0.1,
                    "tooltip": "Penalize tokens that appeared at all. >0 encourages new topics."
                }),
                "frequency_penalty": ("FLOAT", {
                    "default": 0.0, "min": -2.0, "max": 2.0, "step": 0.1,
                    "tooltip": "Penalize tokens by frequency. >0 reduces repetition of common words."
                }),  

                # === ОПЦИОНАЛЬНО: ЛИМИТЫ ИЗОБРАЖЕНИЙ (0 = не задано) ===
                "image_min_tokens": ("INT", {
                    "default": 0,  
                    "min": 0, 
                    "max": 8192, 
                    "step": 1,
                    "tooltip": "Min tokens for image embedding. 0 = not set"
                }),
                "image_max_tokens": ("INT", {
                    "default": 0,  
                    "min": 0, 
                    "max": 16384, 
                    "step": 1,
                    "tooltip": "Max tokens for image embedding. 0 = not set"
                }),            
            }
        }
    
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("config",)
    FUNCTION = "build_config"
    CATEGORY = CATEGORY_NAME
    OUTPUT_NODE = False
    
    def build_config(self,
    	             max_tokens: int = 2048,
                     temperature: float = 0.7,
                     top_p: float = 0.92,
                     min_p: float = 0.05,
                     top_k: int = 0,
                     repeat_penalty: float = 1.1,
                     presence_penalty: float = 0.0,
                     frequency_penalty: float = 0.0,
                     image_min_tokens: int = 0,
    	             image_max_tokens: int = 0,
                     config_override: str = None):
        
        # 1. Базовый конфиг
        config = {}
        
        # 2. Локальные параметры (None = не применять)
        local_params = {
            "max_tokens": max_tokens,
            "image_min_tokens": image_min_tokens if image_min_tokens > 0 else None,
            "image_max_tokens": image_max_tokens if image_max_tokens > 0 else None,
            "temperature": temperature,
            "top_p": top_p,
            "min_p": min_p,
            "top_k": top_k, 
            "repeat_penalty": repeat_penalty,
            "presence_penalty": presence_penalty if presence_penalty != 0.0 else None,
            "frequency_penalty": frequency_penalty if frequency_penalty != 0.0 else None,
        }
       
        # 3. Применяем локальные (пропуская None)
        for k, v in local_params.items():
            if v is not None:
                config[k] = v
        
        # 4. Применяем config_override
        if config_override and str(config_override).strip():
            try:
                override_dict = config_override_repair(str(config_override))
                config.update(old_names_patch(override_dict))
            except Exception as e:
                raise ValueError(e)   
        
        return (config,)