# basalt_run.py
"""
Запуск моделей через сервер Basalt v0.7.3+ (MoE-оптимизированный движок).

Контракт:
  - run_inference_direct(config) -> (result_dict, None)
  - python basalt_run.py config.json   (main → JSON в stdout)

Сервер запускается этим скриптом:
    python -m serve.server --model ... --host ... --port ...
Уже запущенный сервер не поддерживается.

=====================================================================
ПАРАМЕТРЫ UI-КОНФИГА (строго по порядку из словаря ноды)
Формат: Имя параметра : [Куда транслируется] | Описание | Default
=====================================================================

🔷 Параметры, динамически инжектируемые нодой qwen3vl_node.py
  cache_mode             : [⚠️ Не реализовано] | Режим кеширования модели (keep_vram, save1...) | Default: "keep_vram"
  user_prompt            : payload["messages"] | Итоговый пользовательский промпт | Default: ""
  system_prompt          : payload["messages"] | Итоговый системный_prompt | Default: ""
  images                 : payload["messages"] | Список путей к изображениям или PIL-объектов (подготовлено нодой) | Default: []
  audios                 : [⚠️ Не реализовано] | Список путей к аудиофайлам (подготовлено нодой) | Default: []
  videos                 : [⚠️ Не реализовано] | Список путей к видео или numpy-массивов кадров (подготовлено нодой) | Default: []
  seed                   : payload["seed"] | Сид для генерации | Default: 42
  config_hash            : [⚠️ Не реализовано] | SHA256 хэш конфигурации для кэширования на стороне ноды | Default: ""

📁 Model & Paths
  script                 : [🔷 Параметр ноды] | Выбор backend-скрипта | Default: "qwen3vl_run.py"
  model_path             : --model | Путь к .gguf/.basalt модели | Default: ""
  mmproj_path            : [⚠️ Не реализовано] | Basalt управляет проектором через --vision или bundle | Default: ""

🗄️ Memory & Context
  n_ctx                  : --max-context | Размер контекста | Default: 8192
  n_batch                : --prefill | Размер чанка для обработки промпта | Default: 2048
  n_ubatch               : [⚠️ Не реализовано] | Micro-batch size | Default: 512
  n_keep                 : [⚠️ Не реализовано] | Токены для сохранения в начале KV-кэша | Default: 256
  offload_kqv            : [⚠️ Не реализовано] | Выгрузка KV-кэша на GPU (Basalt управляет этим автоматически) | Default: True
  type_k                 : [⚠️ Не реализовано] | Тип квантования K | Default: "1=F16"
  type_v                 : [⚠️ Не реализовано] | Тип квантования V | Default: "1=F16"
  basalt_kv              : --kv | Тип KV-кэша Basalt (int8/fp8/fp16/nvfp4/q4_0/k8v4/k8v5) | Default: "fp16"
  load_mode              : [⚠️ Не реализовано] | Режим загрузки весов | Default: "-1=AUTO"
  lazy_mode              : [⚠️ Не реализовано] | Ленивая загрузка тензоров | Default: "1=AUTO"
  pool_size              : [⚠️ Не реализовано] | Размер пула памяти | Default: 4194304
  logits_all             : [⚠️ Не реализовано] | Вычисление логитов для всех токенов | Default: False
  swa_full               : [⚠️ Не реализовано] | Полное скользящее окно внимания | Default: False

🎲 Sampling & Generation
  max_tokens             : --max-new, payload["max_tokens"] | Макс. число генерируемых токенов | Default: 2048
  temperature            : payload["temperature"] | Температура сэмплирования | Default: 0.7
  top_p                  : payload["top_p"] | Nucleus sampling | Default: 0.92
  min_p                  : payload["min_p"] | Минимальный порог вероятности токена | Default: 0.05
  top_k                  : payload["top_k"] | Ограничение top-K токенов | Default: 0
  repeat_penalty         : payload["repetition_penalty"] | Штраф за повторения | Default: 1.1
  presence_penalty       : payload["presence_penalty"] | Штраф за присутствие токена | Default: 0.0
  frequency_penalty      : payload["frequency_penalty"] | Штраф за частоту токена | Default: 0.0
  words_to_ban           : [⚠️ Не реализовано] | Запрещенные слова (требует локального токенизатора) | Default: ""

⚙️ Hardware & Acceleration
  n_gpu_layers           : [⚠️ Не реализовано] | Basalt управляет слоями автоматически | Default: -1
  n_cpu_moe              : [⚠️ Не реализовано] | Эксперты на CPU | Default: 0
  cpu_moe                : --resident-experts / --no-pool | Выгрузка всех экспертов MoE в RAM | Default: False
  moe_cache_size         : --resident-budget-gib | Кэш экспертов MoE (в GiB, конвертируется из MB) | Default: 0
  moe_cache_cpu_share    : --prefill-cpu-share | Доля вычислений MoE на CPU при префилле (0.0-1.0) | Default: 0.0
  n_threads              : --pool-workers | CPU потоки для MoE пула | Default: 8
  flash_attn_type        : [⚠️ Не реализовано] | Тип Flash Attention | Default: "-1=AUTO"
  split_mode             : --gpu-mode | Режим распределения GPU (split=LAYER, tensor=ROW) | Default: "0=NONE"
  main_gpu               : [⚠️ Не реализовано] | Индекс основной GPU | Default: 0
  cuda_device            : CUDA_VISIBLE_DEVICES, --gpu | Индексы используемых GPU | Default: ""
  tensor_split           : --tensor-split | Доли модели для каждой GPU (при split_mode=LAYER) | Default: ""
  ram_reserve_mib        : --ram-reserve-mib | Резерв RAM для защиты ОС от OOM | Default: 2048
  vram_reserve_mib       : --vram-reserve-mib | Резерв VRAM для scratch-буферов | Default: 512
  stall_seconds          : --stall-seconds | Таймаут зависания сервера | Default: 120

💬 Chat, Prompts & Variables
  chat_handler           : [⚠️ Не реализовано] | Обработчик чата | Default: "none"
  system_prompt_default  : [🔷 Параметр ноды] | Системный промпт по умолчанию | Default: ""
  system_preset_to_user_prompt : [🔷 Параметр ноды] | Перенос системного промпта в user | Default: False
  user_prompt_after_content    : [logic] | Порядок text/image в content (True = после) | Default: True
  enable_variables       : [🔷 Параметр ноды] | Подстановка {переменных} | Default: False
  add_vision_id          : [⚠️ Не реализовано] | Добавление ID для vision | Default: "auto"
  add_image_id           : [⚠️ Не реализовано] | Шаблон подписи изображений | Default: ""
  add_frame_id           : [⚠️ Не реализовано] | Шаблон подписи кадров видео | Default: ""
  add_audio_id           : [⚠️ Не реализовано] | Шаблон подписи аудио | Default: ""

💭 Thinking & Reasoning
  enable_thinking        : payload["enable_thinking"] | Включение режима рассуждений | Default: False
  reasoning_effort       : payload["reasoning_effort"] | Уровень усилий рассуждений (off/low/high/xhigh) | Default: "high"
  reasoning_effort_custom: payload["reasoning_effort"] | Кастомный уровень (переопределяет выше) | Default: ""
  remove_thinking        : [⚠️ Не реализовано] | Извлечение <think> блоков из ответа | Default: False
  preserve_thinking      : [⚠️ Не реализовано] | Сохранение рассуждений из предыдущих ходов | Default: False
  force_reasoning        : [⚠️ Не реализовано] | Принудительный режим рассуждений | Default: False
  reasoning_budget       : payload["reasoning_budget"] | Бюджет токенов на рассуждения (-1 = без лимита) | Default: -1
  reasoning_start_in_prompt  : [⚠️ Не реализовано] | Указание, что <think> уже открыт в промпте | Default: False
  reasoning_budget_message   : [⚠️ Не реализовано] | Сообщение при исчерпании бюджета | Default: ""
  reasoning_start_max_tokens : [⚠️ Не реализовано] | Макс. токенов для поиска маркера начала | Default: 32
  reasoning_start        : [⚠️ Не реализовано] | Маркер начала рассуждений | Default: "<think>"
  reasoning_end          : [⚠️ Не реализовано] | Маркер конца рассуждений | Default: "</think>"
  answer_delimiter       : [⚠️ Не реализовано] | Делимитер начала реального ответа | Default: ""
  reasoning_tokenizer_patch  : [⚠️ Не реализовано] | Патч токенизатора для стриминга | Default: True

📝 Prompt Template
  raw_mode               : [⚠️ Не реализовано] | Сырой режим промпта | Default: False
  prompt_template        : [⚠️ Не реализовано] | Кастомный шаблон промпта | Default: ""
  stop                   : payload["stop"] | Стоп-последовательности (парсится из CSV/JSON) | Default: ""

🖼️ Multimodal & Media
  force_mmproj           : [⚠️ Не реализовано] | Принудительная загрузка mmproj | Default: False
  basalt_vision          : --vision | Режим зрения Basalt (dynamic/static/none) | Default: "dynamic"
  image_min_tokens       : [⚠️ Не реализовано] | Мин. токены для эмбеддингов изображения | Default: 0
  image_max_tokens       : [⚠️ Не реализовано] | Макс. токены для эмбеддингов изображения | Default: 0
  max_images             : [🔷 Параметр ноды] | Лимит входящих изображений | Default: 10
  max_frames             : [🔷 Параметр ноды] | Лимит кадров видео | Default: 24
  max_audios             : [🔷 Параметр ноды] | Лимит аудио клипов | Default: 3
  audio_sample_rate      : [🔷 Параметр ноды] | Частота дискретизации аудио | Default: 0
  image_quality          : [logic] | Качество JPEG при кодировании изображений (1-100) | Default: 95
  frame_quality          : [⚠️ Не реализовано] | Качество JPEG для кадров видео | Default: 75
  video_mode             : [⚠️ Не реализовано] | Режим обработки видео (native/images) | Default: "native"
  video_ffmpeg_bin_dir   : [⚠️ Не реализовано] | Путь к ffmpeg | Default: ""
  video_fps_target       : [⚠️ Не реализовано] | Целевой FPS для видео | Default: 1.0
  video_timestamp_interval_ms: [⚠️ Не реализовано] | Интервал меток времени в видео | Default: 5000
  video_no_soundtrack    : [⚠️ Не реализовано] | Игнорировать аудиодорожку видео | Default: True
  mmproj_batch_max_tokens: [⚠️ Не реализовано] | Макс. батч для mmproj | Default: 1024
  image_content_key      : [logic] | Ключ для image part в payload | Default: "image_url"
  audio_content_key      : [⚠️ Не реализовано] | Ключ для audio part | Default: "input_audio"
  video_content_key      : [⚠️ Не реализовано] | Ключ для video part | Default: "video"

⚡ Speculative Decoding
  speculative_enabled    : [logic] | Включает блок speculative в CLI | Default: False
  speculative_type       : --drafter | Тип спекулятивного декодирования (mtp/dflash2/dspark) | Default: "3=MTP..."
  draft_n_max            : --spec | Макс. число draft токенов (окно = draft + 1) | Default: 2
  draft_p_min            : --draft-p-min | Порог принятия draft токена | Default: 0.0
  draft_model_path       : --draft-model | Путь к внешней draft модели (для DFlash/DSpark) | Default: ""
  draft_n_gpu_layers     : [⚠️ Не реализовано] | Слои draft модели на GPU | Default: -1
  draft_n_ubatch         : [⚠️ Не реализовано] | Micro-batch draft модели | Default: 0
  draft_cpu_moe          : [⚠️ Не реализовано] | Эксперты draft модели на CPU | Default: False
  draft_n_cpu_moe        : [⚠️ Не реализовано] | Число слоев экспертов draft на CPU | Default: 0
  draft_backend_sampling : [⚠️ Не реализовано] | Использование backend sampler для draft | Default: True
  ngram_size_n           : --suffix-draft-n | Размер n-gram окна | Default: 8
  ngram_size_m           : --suffix-draft-m | Макс. длина продолжения n-gram | Default: 16
  ngram_min_hits         : --suffix-draft-min-hits | Мин. совпадений для предложения draft | Default: 1
  ngram_max_entries_per_key: --suffix-draft-max-entries | Макс. продолжений на ключ n-gram | Default: 4
  ctx_checkpoints        : [⚠️ Не реализовано] | Чекпоинты контекста | Default: 0
  checkpoint_on_device   : [⚠️ Не реализовано] | Хранение чекпоинтов в VRAM | Default: False

🔢 Embeddings & TTS
  extract_embedding      : [⚠️ Не реализовано] | Режим извлечения эмбеддингов | Default: False
  pooling_type           : [⚠️ Не реализовано] | Стратегия пулинга | Default: "0=NONE"
  tokenizer_path         : [⚠️ Не реализовано] | Путь к внешнему токенизатору | Default: ""
  embedding_scale        : [⚠️ Не реализовано] | Масштабирование вектора эмбеддинга | Default: 1.0
  convert_emb_to_cond    : [⚠️ Не реализовано] | Конвертация в CONDITIONING ComfyUI | Default: False
  extract_tts            : [⚠️ Не реализовано] | Режим Text-to-Speech | Default: False
  mmproj_use_gpu         : [⚠️ Не реализовано] | Использование GPU для mmproj | Default: True
  mmproj_flash_attn      : [⚠️ Не реализовано] | Flash Attention для mmproj | Default: True
  language               : [⚠️ Не реализовано] | Язык для TTS | Default: ""

🛠️ Debug, System & Advanced
  verbose                : --verbose | Подробный лог движка Basalt | Default: False
  debug                  : --debug, [logic] | Логирование таймингов и этапов скрипта | Default: True
  debug_output           : [logic] | Вывод финального текста LLM в консоль | Default: False
  debug_reasoning        : [⚠️ Не реализовано] | Логирование деталей рассуждений | Default: False
  debug_native_log       : [⚠️ Не реализовано] | Повышение verbosity нативного лога | Default: False
  debug_log_filters      : [⚠️ Не реализовано] | Фильтры лога | Default: ""
  raw_output             : [⚠️ Не реализовано] | Отключение strip() для вывода | Default: False
  streaming_mode         : payload["stream"] | Включение потоковой генерации | Default: True
  clearing_cache         : [⚠️ Не реализовано] | Очистка кэша | Default: True
  force_gc_start         : [🔷 Параметр ноды] | Принудительный GC перед стартом (логика ноды) | Default: False
  force_gc_unload        : [logic] | Принудительный GC после выгрузки (в unload_llama_model) | Default: False
  batch_limit            : [🔷 Параметр ноды] | Лимит батча (логика ноды) | Default: 10
  interrupt_mode         : [🔷 Параметр ноды] | Режим прерывания (логика ноды) | Default: "interrupt"
  extra                  : [🔷 Параметр ноды] | Дополнительные JSON аргументы | Default: ""

🌐 Server Options
  server_dir             : [logic] | Папка Basalt (содержит serve/ и bin/) | Default: ""
  server_python_exe      : [logic] | Интерпретатор Python для сервера | Default: ""
  server_engine_bin      : --engine-bin | Явный путь к basalt.exe | Default: ""
  server_host            : --host | Хост для бинда сервера | Default: "127.0.0.1"
  server_port            : --port | Порт сервера (0 = автовыбор) | Default: 8080
  server_ready_timeout   : [logic] | Таймаут ожидания готовности сервера (сек) | Default: 240
  server_request_timeout : [logic] | Таймаут коротких HTTP запросов (сек) | Default: 30
  server_chat_timeout    : [logic] | Таймаут генерации чата (сек) | Default: 1800
  server_unload_strategy : [logic] | Стратегия выгрузки (kill / unload) | Default: "kill"
  server_extra_args      : [CLI append] | Дополнительные аргументы CLI для сервера | Default: ""

⚠️ Нет в конфигураторе, но парамет принимается скриптом
  grammar_enabled
  grammar
  tfs
  typical_p
  top_a
  dynatemp_range
  dynatemp_exponent
"""

import os
import io
import gc
import sys
import json
import time
import base64
import ctypes
import socket
import threading
import traceback
import subprocess
import urllib.request
import urllib.error
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from PIL import Image

current_dir = str(Path(__file__).parent)
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from debug_print import _debug_print, _debug_info
from helpers import _parse_strings_list, _parse_float_list

def _find_engine_bin(basalt_dir: str, config: Dict[str, Any]) -> str:
    explicit = (config.get("server_engine_bin") or "").strip()
    if explicit:
        p = Path(explicit)
        if not p.exists():
            raise RuntimeError(f"server_engine_bin does not exist: {explicit}")
        return str(p.resolve())

    bin_dir = Path(basalt_dir) / "bin"
    for name in ("basalt.exe", "basalt"):
        p = bin_dir / name
        if p.exists():
            return str(p.resolve())
    raise RuntimeError(
        f"Basalt engine not found: expected {bin_dir / 'basalt.exe'} "
        f"(or 'basalt' on Linux). Check server_dir "
        f"or specify server_engine_bin."
    )
# ---------------------------------------------------------------------
# Состояние сервера (всегда owned)
# ---------------------------------------------------------------------

_SERVER = {
    "proc": None,
    "job": None,
    "base_url": None,
    "last_alias": None,
    "log_tail": [],     # последние строки лога сервера
    "config": None, 
}


# ---------------------------------------------------------------------
# Windows Job Object — гарантированно убивает всё дерево процессов
# ---------------------------------------------------------------------

class _WindowsJob:
    def __init__(self):
        self.kernel32 = ctypes.windll.kernel32
        self.job = self.kernel32.CreateJobObjectW(None, None)
        info = (ctypes.c_byte * 144)()
        # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
        ctypes.cast(info, ctypes.POINTER(ctypes.c_uint32))[4] = 0x2000
        self.kernel32.SetInformationJobObject(self.job, 9, info, 144)

    def attach(self, proc: subprocess.Popen):
        if self.job:
            self.kernel32.AssignProcessToJobObject(self.job, int(proc._handle))

    def close(self):
        if self.job:
            self.kernel32.CloseHandle(self.job)
            self.job = None


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _http_json(url, payload=None, method="GET", timeout=30):
    data = None
    headers = {"Content-Type": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")

    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            if not body.strip():
                return None, resp.status
            return json.loads(body), resp.status
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(body)
        except Exception:
            parsed = {"error": body}
        return parsed, e.code
    except Exception as e:
        return {"error": str(e)}, 0

def _find_basalt_dir(config: Dict[str, Any]) -> str:
    explicit = (config.get("server_dir") or "").strip()
    if explicit:
        p = Path(explicit)
        if not p.is_dir():
            raise RuntimeError(f"server_dir does not exist: {explicit}")
        return str(p.resolve())

    candidates = [
        Path(current_dir) / "basalt",
        Path("C:/AI/basalt"),
        Path("C:/basalt"),
    ]
    for c in candidates:
        try:
            c = c.resolve()
        except Exception:
            continue
        if (c / "serve").is_dir():
            return str(c)

    raise RuntimeError(
        "server_dir is not set and could not be found automatically. "
        "Please specify 'server_dir' in the config (the directory containing 'serve/' and 'bin/')."
    )


def _find_python_exe(config: Dict[str, Any]) -> str:
    explicit = (config.get("server_python_exe") or "").strip()
    if explicit and Path(explicit).exists():
        return explicit
    return sys.executable


# ---------------------------------------------------------------------
# Команда запуска сервера
# ---------------------------------------------------------------------

def _build_server_cmd(config: Dict[str, Any], basalt_dir: str, host: str, port: int) -> List[str]:
    """
    Собирает команду запуска basalt.exe с преобразованием UI-параметров в CLI-флаги.
    """
    python_exe = _find_python_exe(config)
    model_path = (config.get("model_path") or "").strip()
    if not model_path:
        raise ValueError("model_path required for Basalt")

    engine_bin = _find_engine_bin(basalt_dir, config)

    cmd = [
        python_exe, "-m", "serve.server",
        "--model", model_path,
        "--engine-bin", engine_bin,
        "--host", host,
        "--port", str(port),
    ]

    # === Вспомогательная функция для добавления флагов ===
    def _add(key, flag, cast=str, default=None):
        v = config.get(key, default)
        if v is not None and str(v).strip() != "":
            cmd.extend([flag, str(cast(v))])

    def _add_int(key, flag):
        """Строгое приведение к int для N-gram параметров"""
        raw = config.get(key)
        if raw is None or str(raw).strip() == "":
            return
        try:
            val = int(raw)
        except (ValueError, TypeError) as e:
            raise RuntimeError(
                f"The parameter {key} must be an integer; received {raw!r}"
            ) from e
        cmd.extend([flag, str(val)])

    # === 1. БАЗОВЫЕ ПАРАМЕТРЫ (прямой маппинг) ===
    _add("n_ctx", "--max-context", int)
    _add("max_tokens", "--max-new", int)
    
    kv = config.get("basalt_kv", "fp16")
    if kv and kv != "fp16":
        cmd.extend(["--kv", kv])

    # === 2. GPU И МУЛЬТИ-GPU (с преобразованием) ===
    
    # split_mode: 0=NONE, 1=LAYER, 2=ROW → --gpu-mode split/tensor
    split_mode = config.get("split_mode", "0=NONE")
    if split_mode == "1=LAYER":
        cmd.extend(["--gpu-mode", "split"])
    elif split_mode == "2=ROW":
        cmd.extend(["--gpu-mode", "tensor"])
    # 0=NONE → флаг не передаем (по умолчанию single GPU)

    # cuda_device: "0" или "0,1" → --gpu и CUDA_VISIBLE_DEVICES
    cuda_device = (config.get("cuda_device") or "").strip()
    if cuda_device:
        os.environ["CUDA_VISIBLE_DEVICES"] = cuda_device
        cmd.extend(["--gpu", cuda_device])

    # tensor_split: "[0.7, 0.3]" → --tensor-split (только для split режима)
    tensor_split = _parse_float_list(config.get("tensor_split"))
    if tensor_split and split_mode == "1=LAYER":
        cmd.extend(["--tensor-split", ",".join(str(x) for x in tensor_split)])

    # === 3. УПРАВЛЕНИЕ ПАМЯТЬЮ И MOE ===
    #
    # Взаимоисключающие режимы (порядок приоритета):
    #   cpu_moe=True               → --resident-experts  (все эксперты в RAM, пул не нужен)
    #   cpu_moe=False + moe_mb>0   → --resident-budget-gib [--prefill-cpu-share]  (пул активен)
    #   cpu_moe=False + moe_mb=0   → --no-pool --expert-cache auto  (пул выключен)
    moe_mb = int(config.get("moe_cache_size", 0) or 0)
    cpu_moe = bool(config.get("cpu_moe"))

    cpu_share_raw = config.get("moe_cache_cpu_share")
    try:
        cpu_share = float(cpu_share_raw) if cpu_share_raw is not None else 0.0
    except (ValueError, TypeError):
        cpu_share = 0.0

    if cpu_share > 1.0:
        print(
            f"[basalt] WARNING: moe_cache_cpu_share={cpu_share} > 1.0 — "
            f"ignored (expected 0.0–1.0).",
            file=sys.stderr,
        )

    if cpu_moe:
        # Все эксперты в RAM — пул и --prefill-cpu-share не нужны
        cmd.extend(["--resident-experts"])
    elif moe_mb > 0:
        # Явный бюджет пула → пул активен, --no-pool не передаём
        cmd.extend(["--resident-budget-gib", str(round(moe_mb / 1024, 2))])
        if 0.0 < cpu_share <= 1.0:
            cmd.extend(["--prefill-cpu-share", str(cpu_share)])
    else:
        # Пул не настроен → отключаем и просим adaptive кэш
        cmd.append("--no-pool")
        cmd.extend(["--expert-cache", "auto"])
        if cpu_share > 0.0:
            print(
                f"[basalt] WARNING: moe_cache_cpu_share={cpu_share}, but "
                f"moe_cache_size=0 — the expert pool is not configured; the parameter "
                f"has been ignored.",
                file=sys.stderr,
            )

    # === 4. ЗАЩИТА СИСТЕМЫ (критично для Windows) ===
    
    # ram_reserve_mib: сколько RAM оставить системе
    ram_reserve = config.get("ram_reserve_mib", 2048)
    cmd.extend(["--ram-reserve-mib", str(ram_reserve)])

    # vram_reserve_mib: сколько VRAM оставить свободной
    vram_reserve = config.get("vram_reserve_mib", 512)
    cmd.extend(["--vram-reserve-mib", str(vram_reserve)])

    # stall_seconds: таймаут зависания
    stall = config.get("stall_seconds", 120)
    cmd.extend(["--stall-seconds", str(stall)])

    # === 5. SPECULATIVE DECODING ===
    if config.get("speculative_enabled"):
        spec_type = (config.get("speculative_type") or "").strip()

        # Классификация по UI-строке ("3=MTP (...)", "7=N-gram ...") — подстрока + префикс номера.
        is_mtp    = ("MTP"    in spec_type) or spec_type.startswith("3=")
        is_dflash = ("DFlash" in spec_type) or spec_type.startswith("4=")
        is_dspark = ("DSpark" in spec_type) or spec_type.startswith("5=")
        is_ngram  = ("N-gram" in spec_type) or spec_type.startswith(("7=", "8="))

        if not any((is_mtp, is_dflash, is_dspark, is_ngram)):
            raise RuntimeError(
                f"speculative_type={spec_type!r} not recognized. "
                f"Expected MTP (3=), DFlash (4=), DSpark (5=), N-gram (7=/8=)."
            )

        # N-gram не требует --drafter (работает через --suffix-draft)
        if is_mtp:
            cmd.extend(["--drafter", "mtp"])
        elif is_dflash:
            cmd.extend(["--drafter", "dflash2"])
        elif is_dspark:
            cmd.extend(["--drafter", "dspark"])

        # draft_n_max → --spec N (окно верификации = draft + 1)
        draft_max = int(config.get("draft_n_max", 2) or 2)
        cmd.extend(["--spec", str(draft_max + 1)])

        # draft_p_min → --draft-p-min (только если явно > 0)
        draft_p_min_raw = config.get("draft_p_min")
        try:
            draft_p_min = float(draft_p_min_raw) if draft_p_min_raw is not None else 0.0
        except (ValueError, TypeError):
            draft_p_min = 0.0
        if draft_p_min > 0.0:
            cmd.extend(["--draft-p-min", str(draft_p_min)])

        # draft_model_path — только для DFlash/DSpark.
        # Внешний MTP-драфтер пока не поддержан → райс с описанием.
        # N-gram + external draft_model бессмыслен → райс.
        draft_model = (config.get("draft_model_path") or "").strip()
        if draft_model:
            if is_dflash or is_dspark:
                cmd.extend(["--draft-model", draft_model])
            elif is_mtp:
                raise RuntimeError(
                    "Incompatible parameters: speculative_type=MTP + "
                    "draft_model_path (external draft). An external MTP drafter "
                    "(e.g., mtp-Q8_0.gguf) is NOT currently supported by this "
                    "script. Please clear draft_model_path to use the "
                    "built-in MTP, or select DFlash/DSpark if using an external "
                    "draft model."
                )
            elif is_ngram:
                raise RuntimeError(
                    f"Incompatible parameters: speculative_type={spec_type!r} "
                    f"(N-gram) does not use an external draft model, but "
                    f"draft_model_path={draft_model!r} is specified. Please clear "
                    f"draft_model_path."
                )

        # N-gram: --suffix-draft + 4 int-флага через _add_int
        # (имена флагов --suffix-draft-* — допущение; если CLI Basalt
        #  использует другие, правится здесь в 4 строках).
        if is_ngram:
            cmd.append("--suffix-draft")
            _add_int("ngram_size_n",              "--suffix-draft-n")
            _add_int("ngram_size_m",              "--suffix-draft-m")
            _add_int("ngram_min_hits",            "--suffix-draft-min-hits")
            _add_int("ngram_max_entries_per_key", "--suffix-draft-max-entries")

    # === 6. BATCH И ПОТОКИ ===
    
    # n_batch → --prefill CHUNK (размер чанка для обработки промпта)
    n_batch = config.get("n_batch")
    if n_batch and n_batch > 0:
        cmd.extend(["--prefill", str(n_batch)])

    # n_threads → --pool-workers N (CPU воркеры для MoE)
    n_threads = config.get("n_threads")
    if n_threads and n_threads > 0:
        cmd.extend(["--pool-workers", str(n_threads)])

    # === 7. VISION ===
    
    vision = (config.get("basalt_vision") or "").strip()
    if vision and vision != "none":
        cmd.extend(["--vision", vision])

    # === 8. DEBUG И СИСТЕМНЫЕ ФЛАГИ ===
    
    if config.get("verbose"):
        cmd.append("--verbose")
    
    if config.get("debug"):
        cmd.append("--debug")

    # grammar: поддержка JSON-schema и tool-calls
    if config.get("grammar_enabled", False):
        cmd.append("--grammar")

    # === 9. EXTRA ARGS (ручной проброс) ===
    extra_args = config.get("server_extra_args")
    if extra_args:
        if isinstance(extra_args, str):
            # Строка с пробелами: "--arg1 val --arg2"
            cmd.extend(extra_args.split())
        elif isinstance(extra_args, list):
            # Список: ["--arg1", "val"]
            cmd.extend(extra_args)

    return cmd

# ---------------------------------------------------------------------
# Запуск / остановка сервера
# ---------------------------------------------------------------------

def _stop_server(debug: bool = True):
    t = time.perf_counter()
    job = _SERVER.get("job")
    proc = _SERVER.get("proc")
    if job:
        try:
            job.close()  # KILL_ON_JOB_CLOSE убивает дерево
        except Exception:
            pass
    if proc and proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
    # Сбрасываем всё runtime-состояние
    _SERVER.update(
        proc=None,
        job=None,
        base_url=None,
        last_alias=None,
        log_tail=[],
    )
    _debug_print(debug, "basalt: server stopped", t, file=sys.stderr)


def _start_server(config: Dict[str, Any], debug: bool) -> str:
    t0 = time.perf_counter()
    basalt_dir = _find_basalt_dir(config)

    bind_host = (config.get("server_host") or "127.0.0.1").strip()
    # Клиент не может подключиться к 0.0.0.0 — используем localhost
    connect_host = "127.0.0.1" if bind_host in ("0.0.0.0", "::") else bind_host

    port_cfg = config.get("server_port", 8080)
    port = int(port_cfg) if port_cfg else _find_free_port()
    base_url = f"http://{connect_host}:{port}"

    cmd = _build_server_cmd(config, basalt_dir, bind_host, port)

    _debug_print(debug, "basalt: launch", t0,
             text=" ".join(str(x) for x in cmd) + f" (cwd={basalt_dir})",
             file=sys.stderr)

    # ВАЖНО: печатаем стабильным print, а не _debug_print — чтобы URL был виден всегда
    print(f"[basalt] web UI / stats : http://{connect_host}:{port}/", file=sys.stderr)
    print(f"[basalt] OpenAI API     : http://{connect_host}:{port}/v1", file=sys.stderr)

    job = _WindowsJob() if os.name == "nt" else None
    t1 = time.perf_counter()
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=basalt_dir,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
    except FileNotFoundError as e:
        raise RuntimeError(f"Failed to start the server: {e}\ncmd: {' '.join(cmd)}")

    if job:
        job.attach(proc)
    _debug_print(debug, "basalt: process spawned", t1, text=f"pid={proc.pid}", file=sys.stderr)

    # Читаем вывод сервера в фоновом потоке, чтобы не блокировать pipe
    log_tail: List[str] = []

    def _reader():
        try:
            for raw in iter(proc.stdout.readline, b""):
                line = raw.decode("utf-8", errors="replace").rstrip()
                log_tail.append(line)
                if len(log_tail) > 500:
                    del log_tail[:250]
                if config.get("verbose"):
                    print(f"[basalt-srv] {line}", file=sys.stderr)
        except Exception:
            pass

    threading.Thread(target=_reader, daemon=True).start()

    _SERVER.update(proc=proc, job=job, base_url=base_url, log_tail=log_tail)

    # Ждём /v1/models с проверкой живости процесса
    timeout = int(config.get("server_ready_timeout", 240))
    t2 = time.perf_counter()
    _debug_print(debug, "basalt: waiting ready", t2, file=sys.stderr)

    deadline = time.time() + timeout
    last_err = None
    while time.time() < deadline:
        if proc.poll() is not None:
            tail = "\n".join(log_tail[-40:])
            _SERVER.update(proc=None, job=None, base_url=None)
            raise RuntimeError(
                f"Basalt server exited with code {proc.returncode}.\n"
                f"cmd: {' '.join(cmd)}\n"
                f"output tail:\n{tail}"
            )
        try:
            data, status = _http_json(f"{base_url}/v1/models", timeout=3)
            if status == 200:
                # ждём, пока модель станет loaded (или сразу ready)
                models = data.get("data") or data.get("models") or []
                for m in models:
                    raw = m.get("status") or m.get("state") or ""
                    if isinstance(raw, dict):
                        raw = raw.get("value") or raw.get("state") or ""
                    val = str(raw).strip().lower()
                    if val in ("loaded", "ready", "ok"):
                        _debug_print(debug, "basalt: ready", t2, file=sys.stderr)
                        return base_url
        except Exception as e:
            last_err = str(e)
        time.sleep(0.5)

    tail = "\n".join(log_tail[-40:])
    _SERVER.update(proc=None, job=None, base_url=None)
    raise RuntimeError(
        f"Server readiness timeout ({timeout} s). last_err={last_err}\n"
        f"cmd: {' '.join(cmd)}\n"
        f"output tail:\n{tail}"
    )


def _ensure_server(config: Dict[str, Any], debug: bool) -> str:
    proc = _SERVER.get("proc")
    if proc is not None and proc.poll() is None:
        return _SERVER["base_url"]
    return _start_server(config, debug)


# ---------------------------------------------------------------------
# Модель через API
# ---------------------------------------------------------------------

def _extract_loaded(models: List[Dict[str, Any]]) -> List[str]:
    loaded = []
    for m in models:
        mid = m.get("id") or m.get("model")
        raw = m.get("status") or m.get("state") or ""
        if isinstance(raw, dict):
            raw = raw.get("value") or raw.get("state") or ""
        val = str(raw).strip().lower()
        if val in ("loaded", "ready", "ok") and not m.get("asleep"):
            loaded.append(mid)
    return loaded


def _ensure_model_loaded(base_url: str, config: Dict[str, Any], debug: bool) -> str:
    """
    Возвращает реальный ID модели на сервере (для payload запросов).
    Реальный ID берётся из /v1/models (имя из --model без .basalt).
    """
    t = time.perf_counter()
    req_timeout = int(config.get("server_request_timeout", 30))

    data, status = _http_json(f"{base_url}/v1/models", timeout=req_timeout)
    if status != 200:
        raise RuntimeError(f"/v1/models failed: {status} {data}")

    models = data.get("data") or data.get("models") or []
    loaded = _extract_loaded(models)

    if debug:
        ids = [m.get("id") or m.get("model") for m in models]
        print(f"[basalt] models: loaded={loaded} all={ids}",
              file=sys.stderr)

    # 1. Уже что-то загружено — используем реальный ID
    if loaded:
        real_id = loaded[0]
        _debug_print(debug, "basalt: model already loaded", t,
                     text=real_id, file=sys.stderr)
        return real_id

    if not models:
        raise RuntimeError("There are no models in /v1/models")

    model_ids = [m.get("id") or m.get("model") for m in models]
    model_ids = [x for x in model_ids if x]
    if not model_ids:
        raise RuntimeError(f"Could not determine model IDs from {models}")

    target = model_ids[0]

    _debug_print(debug, "basalt: /v1/load", t,
                 text=f"target={target!r}",
                 file=sys.stderr)

    # 1. /v1/load с реальным ID
    data2, st2 = _http_json(f"{base_url}/v1/load",
                            payload={"model": target},
                            method="POST", timeout=600)
    if st2 in (200, 202):
        return target

    if debug:
        print(f"[basalt] /v1/load(model) failed ({st2}): {data2}; "
              f"trying an empty payload", file=sys.stderr)

    # 2. /v1/load с пустым payload — сервер сам возьмёт preset
    data3, st3 = _http_json(f"{base_url}/v1/load",
                            payload={},
                            method="POST", timeout=600)
    if st3 in (200, 202):
        return target

    # 3. wake
    data4, st4 = _http_json(f"{base_url}/v1/models/{target}/wake",
                            payload={}, method="POST", timeout=180)
    if st4 in (200, 202):
        return target

    raise RuntimeError(
        f"Failed to load the model {target!r}: "
        f"load(model)={st2} {data2}; "
        f"load(empty)={st3} {data3}; "
        f"wake={st4} {data4}"
    )


# ---------------------------------------------------------------------
# Изображения и сообщения
# ---------------------------------------------------------------------

def _build_image_part(image_item, config: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    key = config.get("image_content_key") or "image_url"
    quality = int(config.get("image_quality", 95))

    def _encode(img: Image.Image) -> str:
        buf = io.BytesIO()
        if img.mode != "RGB":
            img = img.convert("RGB")
        img.save(buf, format="JPEG", quality=quality, optimize=True)
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        return f"data:image/jpeg;base64,{b64}"

    if isinstance(image_item, Image.Image):
        return {"type": key, key: {"url": _encode(image_item)}}
    if isinstance(image_item, str):
        p = Path(image_item)
        if p.exists():
            with Image.open(p) as img:
                img.load()
                url = _encode(img)
            return {"type": key, key: {"url": url}}
        print(f"[basalt] image not found: {image_item}", file=sys.stderr)
        return None
    print(f"[basalt] unsupported image type: {type(image_item)}", file=sys.stderr)
    return None


def _build_messages(config: Dict[str, Any], images: List[Any]) -> List[Dict[str, Any]]:
    system_prompt = (config.get("system_prompt") or "").strip()
    user_prompt = (config.get("user_prompt") or "").strip()

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    if not images:
        messages.append({"role": "user", "content": user_prompt})
        return messages

    after = config.get("user_prompt_after_content", True)
    parts = []
    if user_prompt and not after:
        parts.append({"type": "text", "text": user_prompt})
    for img in images:
        p = _build_image_part(img, config)
        if p:
            parts.append(p)
    if user_prompt and after:
        parts.append({"type": "text", "text": user_prompt})
    messages.append({"role": "user", "content": parts})
    return messages

def _build_payload(config: Dict[str, Any], alias: str,
                   messages: List[Dict[str, Any]], tokenizer=None) -> Dict[str, Any]:
    """
    Формирует JSON payload для POST /v1/chat/completions.
    Сигнатура расширена опциональным tokenizer, вызов в _inference не меняется.
    """
    payload: Dict[str, Any] = {
        "model": alias,
        "messages": messages,
        "stream": bool(config.get("streaming_mode", True)),
    }

    # === 1. ЛИМИТЫ И БАЗОВЫЙ СЕМПЛИНГ (с сохранением дефолтов UI) ===
    payload["max_tokens"] = int(config.get("max_tokens", 2048))
    payload["temperature"] = float(config.get("temperature", 0.7))
    payload["top_p"] = float(config.get("top_p", 0.92))

    for key, cast in (
        ("min_p", float),
        ("top_k", int),
        ("seed", int),
    ):
        v = config.get(key)
        if v is not None:
            payload[key] = cast(v)

    # === 2. ШТРАФЫ (Penalties) ===
    for key, dst, cast in (
        ("repeat_penalty", "repetition_penalty", float),
        ("presence_penalty", "presence_penalty", float),
        ("frequency_penalty", "frequency_penalty", float),
    ):
        v = config.get(key)
        if v is not None:
            payload[dst] = cast(v)

    # === 3. СТОП-СЛОВА ===
    stop = _parse_strings_list(config.get("stop"))
    if stop:
        payload["stop"] = stop

    # === 4. THINKING / REASONING ===
    if config.get("enable_thinking") is not None:
        payload["enable_thinking"] = bool(config["enable_thinking"])
        
    effort = (config.get("reasoning_effort_custom") or config.get("reasoning_effort") or "").strip()
    if effort:
        payload["reasoning_effort"] = effort

    reasoning_budget = config.get("reasoning_budget")
    if reasoning_budget is not None and int(reasoning_budget) >= 0:
        payload["reasoning_budget"] = int(reasoning_budget)

    # === 5. ГРАММАТИКА (если включена на сервере) ===
    if config.get("grammar_enabled", False):
        grammar = config.get("grammar")
        if grammar:
            payload["grammar"] = grammar

    # === 6. РАСШИРЕННЫЕ СЕМПЛЕРЫ (требуют --more-samplers on на сервере) ===
    for key in ("tfs", "typical_p", "top_a", "dynatemp_range", "dynatemp_exponent"):
        v = config.get(key)
        if v is not None:
            try:
                fval = float(v)
                # Пропускаем дефолтные/нулевые значения, чтобы не засорять payload
                if key == "typical_p" and fval >= 1.0: continue
                if key in ("tfs", "top_a", "dynatemp_range") and fval <= 0.0: continue
                payload[key] = fval
            except (ValueError, TypeError):
                pass

    return payload


# ---------------------------------------------------------------------
# Chat
# ---------------------------------------------------------------------

def _chat_completion(base_url: str, payload: Dict[str, Any],
                     config: Dict[str, Any], debug: bool) -> Tuple[str, str, Dict, Optional[Dict]]:
    url = f"{base_url}/v1/chat/completions"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    timeout = int(config.get("server_chat_timeout", 1800))

    t0 = time.perf_counter()
    _debug_print(debug, "basalt: POST /v1/chat/completions", t0,
                 text=f"stream={payload.get('stream')} timeout={timeout}",
                 file=sys.stderr)
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code}: {body}")

    if not payload.get("stream", True):
        body = resp.read().decode("utf-8", errors="replace")
        parsed = json.loads(body)
        msg = parsed["choices"][0]["message"]
        out = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or ""
        usage = parsed.get("usage", {})
        _debug_print(debug, "basalt: done (non-stream)", t0, file=sys.stderr)
        return out, reasoning, usage, parsed

    content_parts, reasoning_parts, usage = [], [], {}
    first_chunk = True
    try:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            s = line[5:].strip()
            if s == "[DONE]":
                break
            try:
                chunk = json.loads(s)
            except Exception:
                continue
            if first_chunk:
                first_chunk = False
                _debug_print(debug, "basalt: first chunk", t0, file=sys.stderr)
            if chunk.get("usage"):
                usage = chunk["usage"]
            for c in (chunk.get("choices") or []):
                delta = c.get("delta") or {}
                if delta.get("content"):
                    content_parts.append(delta["content"])
                if delta.get("reasoning_content"):
                    reasoning_parts.append(delta["reasoning_content"])
    finally:
        try:
            resp.close()
        except Exception:
            pass

    _debug_print(debug, "basalt: done (stream)", t0, file=sys.stderr)
    return "".join(content_parts), "".join(reasoning_parts), usage, None

# ---------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------

def _inference(config: Dict[str, Any]) -> Tuple[Dict[str, Any], None]:
    config = dict(config)
    debug = config.get("debug", True)
    _SERVER["config"] = config

    try:
        # 1. Сервер (owned)
        t = time.perf_counter()
        base_url = _ensure_server(config, debug=debug)
        _debug_print(debug, "basalt: server ready", t, text=base_url, file=sys.stderr)

        # 2. Модель
        t = time.perf_counter()
        alias = _ensure_model_loaded(base_url, config, debug=debug)
        _SERVER["last_alias"] = alias
        _debug_print(debug, "basalt: model ready", t, text=alias, file=sys.stderr)

        # 3. Изображения
        images = config.get("images") or config.get("images_path") or []
        if not isinstance(images, list):
            images = [images] if images else []

        t = time.perf_counter()
        messages = _build_messages(config, images)
        payload = _build_payload(config, alias, messages)
        _debug_print(debug, "basalt: payload built", t,
                     text=f"images={len(images)} msgs={len(messages)}",
                     file=sys.stderr)

        # 4. Chat
        output, reasoning, usage, raw = _chat_completion(
            base_url, payload, config, debug=debug
        )

        if config.get("debug_output"):
            print(f"[DEBUG] output: {output}", file=sys.stderr)

        return {
            "status": "success",
            "output": output,
            "data_type": 0,
            "reasoning": reasoning,
            "usage": usage,
        }, None

    except Exception as e:
        return {
            "status": "error",
            "message": str(e),
            "traceback": traceback.format_exc(),
        }, None


def run_inference_direct(config):
    return _inference(config)


def unload_llama_model(gccollect: bool = False, debug: bool = True,
                       target: str = "all"):
    """
    Выгрузка модели. Поведение задаётся config["server_unload_strategy"]:
      - "kill"   (default): /v1/unload + убить сервер (полная очистка VRAM)
      - "unload": только /v1/unload, сервер остаётся жив
    Сигнатура не меняется (контракт с родителем).
    """
    cfg = _SERVER.get("config") or {}
    strategy = str(cfg.get("server_unload_strategy", "kill")).strip().lower()

    base_url = _SERVER.get("base_url")
    alias = _SERVER.get("last_alias")

    if base_url and alias and _SERVER.get("proc") and _SERVER["proc"].poll() is None:
        try:
            _http_json(f"{base_url}/v1/unload",
                       payload={"model": alias}, method="POST", timeout=60)
            if debug:
                print(f"[basalt] model unloaded: {alias}", file=sys.stderr)
        except Exception as e:
            if debug:
                print(f"[basalt] unload warning: {e}", file=sys.stderr)

    if strategy == "unload":
        if debug:
            print("[basalt] server kept alive (server_unload_strategy=unload)",
                  file=sys.stderr)
    else:
        _stop_server(debug=debug)

    if gccollect:
        gc.collect()


# ---------------------------------------------------------------------
# Subprocess mode
# ---------------------------------------------------------------------

def main():
    config = None
    exit_code = 1
    original_stdout_fd = None
    try:
        if len(sys.argv) != 2:
            print(json.dumps({"status": "error", "message": "sys.argv != 2"},
                             ensure_ascii=True), flush=True)
            os._exit(1)

        config_path = sys.argv[1]
        if not Path(config_path).exists():
            print(json.dumps({"status": "error", "message": "Config file not found"},
                             ensure_ascii=True), flush=True)
            os._exit(1)

        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)

        # stdout → stderr, чтобы JSON-результат был только в конце
        try:
            original_stdout_fd = os.dup(1)
            os.dup2(2, 1)
        except OSError:
            pass

        result, _ = _inference(config)

        if original_stdout_fd is not None:
            try:
                os.dup2(original_stdout_fd, 1)
                os.close(original_stdout_fd)
            except OSError:
                pass
            original_stdout_fd = None

        print(json.dumps(result, ensure_ascii=True), flush=True)
        exit_code = 1 if result.get("status") == "error" else 0

    except Exception as e:
        if original_stdout_fd is not None:
            try:
                os.dup2(original_stdout_fd, 1)
                os.close(original_stdout_fd)
            except OSError:
                pass
        print(json.dumps({"status": "error",
                          "message": f"Critical error in main: {e}"},
                         ensure_ascii=True), flush=True)
        exit_code = 1
    finally:
        _stop_server(debug=config.get("debug", True) if config else True)

    os._exit(exit_code)


if __name__ == "__main__":
    main()