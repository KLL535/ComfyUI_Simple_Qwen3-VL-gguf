# strata_run.py
"""
Запуск моделей через сервер Strata (MoE-оптимизированный движок).

Контракт:
  - run_inference_direct(config) -> (result_dict, None)
  - python strata_run.py config.json   (main → JSON в stdout)

Сервер запускается этим скриптом:
    python -m serve.server --engine strata --config <model.json> --host ... --port ...
Уже запущенный сервер не поддерживается.

=====================================================================
ПАРАМЕТРЫ UI-КОНФИГА (строго по порядку из словаря ноды)
Формат: Имя параметра : [Куда транслируется] | Описание | Default
=====================================================================

ВАЖНО: почти все параметры модели/движка/сэмплинга находятся в JSON-конфиге Strata 
(тот, что создаёт приложение Strata при экспорте модели, например:
    C:/Users/<user>/AppData/Local/Strata/install/strata-<model>.json).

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
  model_path             : --config (Strata JSON) | Путь к .json модели, созданному приложением Strata | Default: ""
                           (напрмиер: C:/Users/<user>/AppData/Local/Strata/install/strata-*.json)
  strata_config          : fallback для model_path, если тот не .json | Default: ""

🎲 Sampling & Generation 
  max_tokens             : payload["max_tokens"] | Макс. число генерируемых токенов | Default: 2048
  temperature            : payload["temperature"] | Температура сэмплирования | Default: 0.7
  top_p                  : payload["top_p"] | Nucleus sampling | Default: 0.92
  min_p                  : payload["min_p"] | Минимальный порог вероятности токена | Default: 0.05
  top_k                  : payload["top_k"] | Ограничение top-K токенов | Default: 0
  repeat_penalty         : payload["repetition_penalty"] | Штраф за повторения | Default: 1.1
  presence_penalty       : payload["presence_penalty"] | Штраф за присутствие токена | Default: 0.0
  frequency_penalty      : payload["frequency_penalty"] | Штраф за частоту токена | Default: 0.0

💬 Chat & Prompts 
  system_prompt_default  : [🔷 Параметр ноды] | Системный промпт по умолчанию | Default: ""
  system_preset_to_user_prompt : [🔷 Параметр ноды] | Перенос системного промпта в user | Default: False
  user_prompt_after_content : [logic] | Порядок text vs image в content (True = после) | Default: True
  enable_variables       : [🔷 Параметр ноды] | Подстановка {переменных} | Default: False

💭 Thinking & Reasoning 
  enable_thinking        : payload["enable_thinking"] | Включение режима рассуждений | Default: False
  reasoning_effort       : payload["reasoning_effort"] | Уровень усилий рассуждений (off/low/high/xhigh) | Default: "high"
  reasoning_effort_custom : [logic] | переопределяет reasoning_effort | Default: ""
  reasoning_budget       : payload["reasoning_budget"] | Бюджет токенов на рассуждения (-1 = без лимита) | Default: -1

📝 Prompt Template
  stop                   : payload["stop"] | Стоп-последовательности (парсится из CSV/JSON) | Default: ""

🖼️ Multimodal & Media
  max_images             : [🔷 Параметр ноды] | Лимит входящих изображений | Default: 10
  image_quality          : [logic] | JPEG quality 1-100 | Default: 95
  image_content_key      : [logic] | ключ image part ("image_url") | Default: "image_url"

🛠️ Debug
  verbose                : [logic] | проброс логов сервера в stderr | Default: False
  debug                  : [logic] | тайминги/этапы в stderr | Default: True
  debug_output           : [logic] |финальный текст в stderr | Default: False
  streaming_mode         : payload["stream"] | stream=true в payload | Default: True
  force_gc_start         : [🔷 Параметр ноды] | Принудительный GC перед стартом (логика ноды) | Default: False
  force_gc_unload        : [🔷 Параметр ноды] | Принудительный GC после выгрузки (в unload_llama_model) | Default: False
  batch_limit            : [🔷 Параметр ноды] | Лимит батча (логика ноды) | Default: 10
  interrupt_mode         : [🔷 Параметр ноды] | Режим прерывания (логика ноды) | Default: "interrupt"
  extra                  : [🔷 Параметр ноды] | Дополнительные JSON аргументы | Default: ""

🌐 Server Options
  server_dir             : [logic] | cwd сервера (содержит serve/) | Default: "" (типично: C:/Users/<user>/AppData/Local/Programs/Strata/control)
  server_python_exe      : [logic] | python.exe для сервера | Default: "" (авто)
  server_host            : --host | Default: "127.0.0.1"
  server_port            : --port (0 = автовыбор) | Default: 8080
  server_ready_timeout   : [logic] | таймаут /health, сек | Default: 240
  server_request_timeout : [logic] | таймаут коротких HTTP, сек | Default: 30
  server_chat_timeout    : [logic] | таймаут генерации, сек | Default: 1800
  server_unload_strategy : [logic] | "kill" (полный stop) / "unload" (POST /unload) | Default: "kill"
  server_extra_args      : [logic] | доп. CLI-аргументы (парсятся через shlex) | Default: ""

⚠️ Остальные параметры НЕ используются скриптом — их читает движок Strata из JSON модели. 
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
import shlex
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

from debug_print import _debug_print
from helpers import _parse_strings_list, _parse_float_list

# ---------------------------------------------------------------------
# Состояние сервера (всегда owned)
# ---------------------------------------------------------------------

_SERVER = {
    "proc": None,
    "job": None,
    "base_url": None,
    "log_tail": [],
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

def _find_engine_dir(config: Dict[str, Any]) -> str:
    explicit = (config.get("server_dir") or config.get("strata_dir") or "").strip()
    if explicit:
        p = Path(explicit)
        if (p / "serve").is_dir():
            return str(p.resolve())
        typical = Path.home() / "AppData" / "Local" / "Programs" / "Strata" / "control"
        raise RuntimeError(
            f"server_dir does not contain serve/: {explicit}. "
            f"Point it at the unpacked strata-control-* folder "
            f"(typical: {typical})."
        )

    candidates = [
        Path(current_dir) / "strata",
        Path(current_dir) / "strata-control",
        Path.home() / ".local" / "share" / "strata" / "install",
        Path.home() / "AppData" / "Local" / "Strata" / "install",
        Path.home() / "AppData" / "Local" / "Programs" / "Strata" / "control",
        Path("C:/Strata"),
    ]
    for c in candidates:
        try:
            c = c.resolve()
        except Exception:
            continue
        if (c / "serve").is_dir():
            return str(c)

    tried = "\n  ".join(str(c) for c in candidates)
    raise RuntimeError(
        "Strata control folder not found. Set 'server_dir' in config to the folder "
        "that contains 'serve/' (typical: "
        f"{Path.home() / 'AppData' / 'Local' / 'Programs' / 'Strata' / 'control'}).\n"
        f"Searched:\n  {tried}"
    )


def _find_python_exe(config: Dict[str, Any], strata_dir: str) -> str:
    explicit = (config.get("server_python_exe") or "").strip()
    if explicit and Path(explicit).exists():
        return explicit

    # Python из поставки Strata — приоритетный вариант
    for name in ("python.exe", "python"):
        candidate = Path(strata_dir) / "python" / name
        if candidate.exists():
            return str(candidate.resolve())

    return sys.executable

# ---------------------------------------------------------------------
# Команда запуска сервера
# ---------------------------------------------------------------------

def _build_server_cmd(
    config: Dict[str, Any],
    strata_dir: str,
    host: str,
    port: int,
) -> List[str]:
    python_exe = _find_python_exe(config, strata_dir)

    raw_model_path = str(config.get("model_path") or "").strip()
    raw_strata_cfg = str(config.get("strata_config") or "").strip()

    preset_json = ""
    if raw_model_path.lower().endswith(".json"):
        preset_json = raw_model_path
    elif raw_strata_cfg:
        preset_json = raw_strata_cfg

    if not preset_json:
        typical = Path.home() / "AppData" / "Local" / "Strata" / "install"
        raise RuntimeError(
            "model_path must point to a ready-made Strata model JSON "
            f"(typical: {typical}\\strata-<model>.json)."
        )

    cfg_path = Path(preset_json)
    if not cfg_path.is_file():
        raise RuntimeError(f"Strata config JSON not found: {cfg_path}")

    # Fallback: если в JSON нет поля "tokenizer", ищем рядом
    tokenizer_dir = None
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        data = {}

    if not data.get("tokenizer"):
        for cand in (cfg_path.parent / "tokenizer",
                     cfg_path.parent.parent / "tokenizer"):
            if (cand / "vocab.json").is_file():
                tokenizer_dir = str(cand)
                break

    cmd = [
        python_exe, "-m", "serve.server",
        "--engine", "strata",
        "--config", str(cfg_path),
    ]
    if tokenizer_dir:
        cmd.extend(["--tokenizer", tokenizer_dir])

    cmd.extend(["--host", host, "--port", str(port)])

    extra_args = (config.get("server_extra_args") or "").strip()
    if extra_args:
        cmd.extend(shlex.split(extra_args))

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
    _SERVER.update(
        proc=None,
        job=None,
        base_url=None,
        log_tail=[],
    )
    _debug_print(debug, "strata: server stopped", t, file=sys.stderr)

def _wait_ready(proc, base_url, config, debug, log_tail, cmd):
    timeout = int(config.get("server_ready_timeout", 240))
    deadline = time.time() + timeout
    last_err = None
    while time.time() < deadline:
        if proc.poll() is not None:
            tail = "\n".join(log_tail[-40:])
            _SERVER.update(proc=None, job=None, base_url=None)
            raise RuntimeError(
                f"Strata server exited with code {proc.returncode}.\n"
                f"cmd: {' '.join(cmd)}\noutput tail:\n{tail}"
            )
        data, status = _http_json(f"{base_url}/health", timeout=3)
        if status == 200:
            return base_url
        last_err = f"{status} {data}"
        time.sleep(0.5)
    tail = "\n".join(log_tail[-40:])
    _SERVER.update(proc=None, job=None, base_url=None)
    raise RuntimeError(
        f"Strata readiness timeout ({timeout} s). last_err={last_err}\n"
        f"cmd: {' '.join(cmd)}\noutput tail:\n{tail}"
    )

def _start_server(config: Dict[str, Any], debug: bool) -> str:
    t0 = time.perf_counter()
    server_dir = _find_engine_dir(config)

    bind_host = (config.get("server_host") or "127.0.0.1").strip()
    # Клиент не может подключиться к 0.0.0.0 — используем localhost
    connect_host = "127.0.0.1" if bind_host in ("0.0.0.0", "::") else bind_host

    port_cfg = config.get("server_port")
    if port_cfg is None:
        port = 8080
    elif int(port_cfg) == 0:
        port = _find_free_port()
    else:
        port = int(port_cfg)
    base_url = f"http://{connect_host}:{port}"

    cmd = _build_server_cmd(config, server_dir, bind_host, port)

    _debug_print(debug, "strata: launch", t0,
                 text=" ".join(str(x) for x in cmd) + f" (cwd={server_dir})",
                 file=sys.stderr)

    # Стабильный print, чтобы URL был виден всегда (не через _debug_print)
    print(f"[strata] web UI / stats : http://{connect_host}:{port}/", file=sys.stderr)
    print(f"[strata] OpenAI API     : http://{connect_host}:{port}/v1", file=sys.stderr)

    job = _WindowsJob() if os.name == "nt" else None
    t1 = time.perf_counter()
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=server_dir,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
    except FileNotFoundError as e:
        raise RuntimeError(f"Failed to start the server: {e}\ncmd: {' '.join(cmd)}")

    if job:
        job.attach(proc)
    _debug_print(debug, "strata: process spawned", t1,
                 text=f"pid={proc.pid}", file=sys.stderr)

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
                    print(f"[strata-srv] {line}", file=sys.stderr)
        except Exception:
            pass

    threading.Thread(target=_reader, daemon=True).start()

    _SERVER.update(proc=proc, job=job, base_url=base_url, log_tail=log_tail)

    # Ждём /health с проверкой живости процесса
    _wait_ready(proc, base_url, config, debug, log_tail, cmd)
    return base_url


def _ensure_server(config: Dict[str, Any], debug: bool) -> str:
    proc = _SERVER.get("proc")
    if proc is not None and proc.poll() is None:
        return _SERVER["base_url"]
    return _start_server(config, debug)

# ---------------------------------------------------------------------
# Модель через API
# ---------------------------------------------------------------------

def _ensure_model_loaded(base_url: str, config: Dict[str, Any], debug: bool) -> str:
    t = time.perf_counter()
    req_timeout = int(config.get("server_request_timeout", 30))
    data, status = _http_json(f"{base_url}/v1/models", timeout=req_timeout)
    if status != 200:
        raise RuntimeError(f"/v1/models failed: {status} {data}")

    models = data.get("data") or data.get("models") or []
    ids = [m.get("id") or m.get("model") for m in models
           if (m.get("id") or m.get("model"))]
    if not ids:
        # fallback: имя файла модели без расширения
        stem = Path(config.get("model_path", "")).stem
        if not stem:
            raise RuntimeError(f"No model ids in /v1/models: {models}")
        ids = [stem]

    alias = ids[0]
    _debug_print(debug, "strata: model alias", t, text=alias, file=sys.stderr)
    return alias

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
        print(f"[strata] image not found: {image_item}", file=sys.stderr)
        return None
    print(f"[strata] unsupported image type: {type(image_item)}", file=sys.stderr)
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
                   messages: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Формирует JSON payload для POST /v1/chat/completions."""
    payload: Dict[str, Any] = {
        "model": alias,
        "messages": messages,
        "stream": bool(config.get("streaming_mode", True)),
    }

    max_tok = int(config.get("max_tokens", 2048))
    payload["max_tokens"] = max_tok
    payload["max_completion_tokens"] = max_tok

    payload["temperature"] = float(config.get("temperature", 0.7))
    payload["top_p"] = float(config.get("top_p", 0.92))
    payload["min_p"] = float(config.get("min_p", 0.05))
    payload["top_k"] = int(config.get("top_k", 0))
    payload["seed"] = int(config.get("seed", 42))
    payload["repetition_penalty"] = float(config.get("repeat_penalty", 1.1))
    payload["presence_penalty"] = float(config.get("presence_penalty", 0.0))
    payload["frequency_penalty"] = float(config.get("frequency_penalty", 0.0))

    stop = _parse_strings_list(config.get("stop"))
    if stop:
        payload["stop"] = stop

    payload["enable_thinking"] = bool(config.get("enable_thinking", False))

    effort = (config.get("reasoning_effort_custom")
              or config.get("reasoning_effort") or "high").strip()
    if effort:
        payload["reasoning_effort"] = effort

    reasoning_budget = config.get("reasoning_budget")
    if reasoning_budget is not None and int(reasoning_budget) >= 0:
        payload["reasoning_budget"] = int(reasoning_budget)

    return payload

# ---------------------------------------------------------------------
# Chat
# ---------------------------------------------------------------------

def _chat_completion(base_url: str, payload: Dict[str, Any],
                     config: Dict[str, Any], debug: bool
                     ) -> Tuple[str, str, Dict, Optional[Dict]]:
    url = f"{base_url}/v1/chat/completions"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    timeout = int(config.get("server_chat_timeout", 1800))

    t0 = time.perf_counter()
    _debug_print(debug, "strata: POST /v1/chat/completions", t0,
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
        _debug_print(debug, "strata: done (non-stream)", t0, file=sys.stderr)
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
                _debug_print(debug, "strata: first chunk", t0, file=sys.stderr)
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

    _debug_print(debug, "strata: done (stream)", t0, file=sys.stderr)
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
        _debug_print(debug, "strata: server ready", t, text=base_url, file=sys.stderr)

        # 2. Модель
        t = time.perf_counter()
        alias = _ensure_model_loaded(base_url, config, debug=debug)
        _debug_print(debug, "strata: model ready", t, text=alias, file=sys.stderr)

        # 3. Изображения
        images = config.get("images") or config.get("images_path") or []
        if not isinstance(images, list):
            images = [images] if images else []

        t = time.perf_counter()
        messages = _build_messages(config, images)
        payload = _build_payload(config, alias, messages)

        _debug_print(debug, "strata: payload built", t,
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
    cfg = _SERVER.get("config") or {}
    strategy = str(cfg.get("server_unload_strategy", "kill")).strip().lower()
    base_url = _SERVER.get("base_url")

    if base_url and _SERVER.get("proc") and _SERVER["proc"].poll() is None:
        try:
            _http_json(f"{base_url}/unload", payload={}, method="POST", timeout=60)
            if debug:
                print("[strata] model unloaded", file=sys.stderr)
        except Exception as e:
            if debug:
                print(f"[strata] unload warning: {e}", file=sys.stderr)

    if strategy != "unload":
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
            print(json.dumps({"status": "error",
                              "message": "Config file not found"},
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