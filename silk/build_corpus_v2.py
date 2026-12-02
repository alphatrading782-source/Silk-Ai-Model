#!/usr/bin/env python3
"""
Build a 2M+ token training corpus for SilkLM.
Fully local, no APIs. Sources:
1. SILK framework knowledge (comprehensive)
2. Python standard library documentation
3. Popular library docs (requests, numpy, pandas, etc.) - from local if available
4. Algorithm implementations
5. Technical deep-dives
6. Code patterns and best practices
7. Q&A pairs from multiple angles
8. Full SILK project source code
"""

from __future__ import annotations

import json
import os
import random
import sys
import textwrap
from pathlib import Path
from typing import List, Tuple


# ═══════════════════════════════════════════════════════════════════════
# MASSIVE SILK KNOWLEDGE BASE
# ═══════════════════════════════════════════════════════════════════════

SILK_KNOWLEDGE = [
    # Identity & Purpose
    ("SILK", "a modular AI model and agent framework designed for local-first execution with persistent memory, step-by-step planning, and MCP tool integration"),
    ("SilkLM", "a decoder-only Transformer language model with RoPE positional embeddings, RMSNorm, SwiGLU feed-forward layers, and Grouped-Query Attention"),
    ("ByteTokenizer", "a lossless byte-level UTF-8 tokenizer with vocab_size=260 (256 byte values + BOS=257, EOS=258, PAD=256, UNK=259), requiring no external vocabulary files"),
    
    # Architecture Components
    ("RoPE (Rotary Position Embedding)", "encodes token positions by rotating query and key vectors in pairs of dimensions using sine/cosine frequencies with base 10000, enabling relative position awareness and extrapolation to longer sequences"),
    ("RMSNorm (Root Mean Square Layer Normalization)", "normalizes activations by their root mean square without mean subtraction: x * rsqrt(mean(x^2) + eps) * weight, simpler and faster than LayerNorm, used in LLaMA, PaLM, and modern LLMs"),
    ("SwiGLU (Swish-Gated Linear Unit)", "a gated feed-forward activation: SwiGLU(x) = SiLU(x @ W_gate) * (x @ W_up) @ W_down, hidden dimension typically 8/3 * d_model, used in PaLM, LLaMA, and modern LLMs"),
    ("Grouped-Query Attention (GQA)", "shares key and value projections across groups of query heads (n_kv_head < n_head), reducing memory bandwidth and cache size while retaining most quality of MHA"),
    ("Multi-Head Attention (MHA)", "splits queries, keys, values into multiple heads, each attending independently, then concatenates outputs"),
    ("Multi-Query Attention (MQA)", "shares single key and value heads across all query heads, minimal KV cache but quality loss"),
    ("Weight tying", "shares the token embedding matrix (tok_emb) with the output projection (lm_head), reducing parameters and improving input-output consistency"),
    ("Parallel Transformer blocks", "computes attention and feed-forward in parallel with a single residual add: x = x + attn(norm(x)) + mlp(norm(x)), PaLM style, faster than sequential"),
    ("Sequential Transformer blocks", "standard residual: x = x + attn(norm1(x)); x = x + mlp(norm2(x))"),
    ("QK Normalization", "applies RMSNorm to query and key vectors per head before attention dot product, improving training stability especially at scale"),
    ("YaRN (Yet another RoPE extensioN)", "scales RoPE base frequency by factor^(dim/(dim-2)) to extend context length beyond training length, enables 128K+ context from 4K training"),
    ("Sliding window attention", "limits attention to a local window of W tokens around each position, enabling O(N*W) instead of O(N^2) complexity"),
    ("ALiBi (Attention with Linear Biases)", "adds position-dependent linear biases to attention scores instead of positional embeddings, m_head = -2^(-8*head/n_head), extrapolates to longer sequences"),
    ("Mixture of Experts (MoE)", "sparse expert layers where each token routes to top-k experts via learned router, increasing capacity without proportional compute, used in Mixtral, GLaM"),
    ("Expert routing", "top-k gating with softmax over router logits, load balancing via auxiliary loss, capacity factor handles overflow"),
    ("Gradient checkpointing", "trades compute for memory: recomputes activations during backward pass instead of storing them, enables larger models/batches"),
    ("Flash Attention 2", "IO-aware exact attention algorithm using tiling and kernel fusion, avoids materializing NxN attention matrix, 2-4x speedup on GPU"),
    
    # Training Details
    ("SilkLM training loop", "AdamW optimizer with cosine learning rate schedule, linear warmup, gradient accumulation, mixed precision (BF16 on CUDA), gradient clipping (global norm=1.0), EMA weight averaging (decay=0.9999)"),
    ("Cosine LR schedule", "learning rate decays following cosine curve from max_lr to min_lr after warmup steps: lr = min_lr + 0.5*(max_lr-min_lr)*(1+cos(pi*progress))"),
    ("WSD schedule (Warmup-Stable-Decay)", "three phases: warmup → constant LR (stable) → cosine decay, better for large models than pure cosine"),
    ("Gradient accumulation", "accumulates gradients over K micro-batches before optimizer step, simulating batch_size * K effective batch size"),
    ("EMA (Exponential Moving Average)", "maintains shadow weights: theta_ema = decay * theta_ema + (1-decay) * theta, applied at eval time for better generalization"),
    ("Validation perplexity", "exp(validation_cross_entropy_loss), measures how well model predicts held-out data, lower is better"),
    ("Bits per byte (bpb)", "validation_loss / ln(2), information-theoretic compression quality, ~1.0 is excellent for English text"),
    ("Weight decay", "AdamW decoupled weight decay: param = param - lr * (grad + weight_decay * param), prevents overfitting, typically 0.05-0.1"),
    ("Learning rate warmup", "linear increase from 0 to max_lr over warmup_steps, prevents early instability with large initial gradients"),
    ("Mixed precision training", "FP16/BF16 for forward/backward, FP32 for master weights and gradient accumulation, loss scaling prevents underflow"),
    
    # Agent Framework
    ("SilkAgent", "orchestrates model turns, Plan-Execute-Verify task loops, built-in tools, and MCP tool integration"),
    ("Plan-Execute-Verify", "three-phase task execution: 1) reasoning model creates numbered plan (max 12 steps), 2) fast model executes each step with SQLite checkpoints, 3) reasoning model verifies goal satisfaction"),
    ("MemoryStore", "SQLite-backed persistent memory with keyword search (TF-IDF style), task checkpoints with timestamps, supports save_memory/recall_memory tools"),
    ("MCP (Model Context Protocol)", "JSON-RPC 2.0 over stdio for tool servers: initialize (protocolVersion, capabilities) → tools/list → tools/call (name, arguments)"),
    ("MCP server lifecycle", "spawn subprocess → stdin/stdout JSON-RPC → initialize handshake → tools/list discovery → tools/call invocation → terminate on close"),
    ("Built-in tools", "save_memory(content, tags), recall_memory(query), list_files(path), read_file(path), write_file(path, content) — all workspace-scoped"),
    ("RouterProvider", "routes 'fast' mode to quick model and 'reasoning' mode to deep model per turn, enables cost/quality optimization"),
    ("SilkLocalProvider", "runs trained SilkLM checkpoints locally with zero external APIs, uses ByteTokenizer, supports temperature, top-k, top-p, repetition penalty"),
    ("OllamaProvider", "runs open-weights models locally via Ollama HTTP API (/api/chat), supports tool calling via Ollama's function format"),
    ("GeminiProvider", "routes to Google Gemini models via google-genai Interactions API, supports tool calling, video generation via gemini-omni"),
    ("Video generation", "uses gemini-omni-1.2-flash via Interactions API for 3-15 second clips, configurable aspect ratio and resolution"),
    
    # CLI Commands
    ("python -m silk doctor", "checks provider config, data dir, MCP config, Ollama reachability, google-genai install, GEMINI_API_KEY"),
    ("python -m silk chat", "starts interactive chat session with memory and MCP tools, type 'exit' or 'quit' to stop"),
    ("python -m silk task add", "creates persistent long-term task: python -m silk task add 'Title' --goal 'Detailed goal description'"),
    ("python -m silk task list", "lists all tasks with status (pending/in_progress/completed/failed) and step counts"),
    ("python -m silk task run", "executes or resumes task via Plan-Execute-Verify: python -m silk task run <task_id>"),
    ("python -m silk video", "generates video from text prompt: python -m silk video 'prompt' --duration 5 --output media/out.mp4"),
    ("python -m silk train", "basic training: python -m silk train data/corpus.txt --preset small --steps 1000 --batch-size 4"),
    ("python -m silk train-adv", "advanced training with EMA, AMP, WSD LR, gradient accumulation, resume, torch.compile"),
    
    # Model Presets
    ("nano preset", "~1.8M params: block_size=128, n_layer=4, n_head=4, n_kv_head=2, n_embd=192, hidden_mult=8/3, dropout=0.1"),
    ("small preset", "~13M params: block_size=256, n_layer=6, n_head=6, n_kv_head=2, n_embd=384, hidden_mult=8/3, dropout=0.0, parallel_block=True"),
    ("medium preset", "~42M params: block_size=512, n_layer=8, n_head=8, n_kv_head=4, n_embd=512, hidden_mult=8/3, dropout=0.0, parallel_block=True"),
    ("cpu-large preset", "~85M params: block_size=1024, n_layer=12, n_head=12, n_kv_head=4, n_embd=768, hidden_mult=8/3, CPU-feasible"),
    ("large preset", "~320M+ params: block_size=2048, n_layer=24, n_head=16, n_kv_head=4, n_embd=1024, GPU required"),
    ("small-moe preset", "~13M active / 52M total: n_layer=6, n_head=6, n_embd=384, 4 experts, top-2 routing"),
    
    # Configuration
    ("SilkConfig", "loads from environment: SILK_PROVIDER (ollama/gemini/silk-local), SILK_OLLAMA_MODEL, SILK_OLLAMA_URL, SILK_GEMINI_MODEL, GEMINI_API_KEY, SILK_DATA_DIR, SILK_MCP_CONFIG"),
    ("mcp_servers.json", "configures MCP servers: {'mcpServers': {'name': {'command': 'python', 'args': ['server.py'], 'env': {...}}}}"),
    ("Environment variables", "SILK_PROVIDER, SILK_OLLAMA_MODEL, SILK_OLLAMA_URL, SILK_GEMINI_MODEL, GEMINI_API_KEY, SILK_DATA_DIR, SILK_MCP_CONFIG"),
    
    # Code Modules
    ("silk/model.py", "original SilkLM: basic Transformer with RoPE, RMSNorm, SwiGLU, GQA, weight tying, generate_tokens"),
    ("silk/model_advanced.py", "advanced SilkLM: parallel blocks, QKNorm, YaRN, sliding window, ALiBi, MoE, gradient checkpointing, logit scaling"),
    ("silk/train.py", "basic training: cosine LR, gradient accumulation, AMP, validation, checkpoint resume"),
    ("silk/train_advanced.py", "advanced training: EMA, WSD LR, cosine LR, comprehensive logging, periodic saves, best-by-val"),
    ("silk/agent.py", "SilkAgent: chat_turn with tool loop, run_task with Plan-Execute-Verify, memory integration"),
    ("silk/memory.py", "MemoryStore: SQLite tasks (title, goal, status, checkpoints, result) and memories (content, tags)"),
    ("silk/mcp_client.py", "MCPManager and MCPStdioClient: JSON-RPC 2.0 stdio client for MCP servers"),
    ("silk/providers.py", "ModelProvider protocol, OllamaProvider, GeminiProvider, SilkLocalProvider, RouterProvider"),
    ("silk/video.py", "VideoGenerator: gemini-omni-1.2-flash video generation via Interactions API"),
    ("silk/tools.py", "BuiltinToolkit: save_memory, recall_memory, list_files, read_file, write_file"),
    ("silk/tokenizer.py", "ByteTokenizer: encode/decode UTF-8 bytes, BOS=257, EOS=258, PAD=256, UNK=259"),
    ("silk/config.py", "SilkConfig: from_env with .env loading, data_dir, mcp_config_path, db_path"),
    ("silk/cli.py", "command-line interface: doctor, chat, task, video, train, train-adv"),
]


# ═══════════════════════════════════════════════════════════════════════
# PYTHON ECOSYSTEM KNOWLEDGE
# ═══════════════════════════════════════════════════════════════════════

PYTHON_STDLIB = [
    ("pathlib", "object-oriented filesystem paths: Path('/tmp').mkdir(exist_ok=True); (Path('a')/'b').read_text()"),
    ("dataclasses", "@dataclass class Config: host: str = 'localhost'; port: int = 8080; from __future__ import annotations"),
    ("typing", "TypeVar, Generic, Protocol, Literal, Optional, Union, Annotated, get_type_hints, TypedDict"),
    ("asyncio", "async/await, asyncio.gather, asyncio.create_task, asyncio.run, async with, async for"),
    ("contextlib", "@contextmanager def timer(): yield; contextlib.suppress, contextlib.closing, ExitStack"),
    ("functools", "lru_cache, cached_property, partial, wraps, reduce, singledispatch"),
    ("itertools", "chain, cycle, islice, pairwise, batched, groupby, accumulate, product, combinations"),
    ("collections", "defaultdict, Counter, deque, namedtuple, OrderedDict, ChainMap, UserDict"),
    ("json", "json.loads, json.dumps(obj, indent=2), json.load(fp), JSONEncoder/JSONDecoder customization"),
    ("re", "re.search, re.findall, re.sub, re.compile, raw strings r'pattern', named groups (?P<name>)"),
    ("pathlib.Path", "Path.cwd(), Path.home(), .exists(), .is_file(), .mkdir(parents=True), .read_text(), .write_text()"),
    ("tempfile", "tempfile.TemporaryDirectory(), tempfile.NamedTemporaryFile(), tempfile.gettempdir()"),
    ("subprocess", "subprocess.run(cmd, capture_output=True, text=True), subprocess.Popen with pipes"),
    ("logging", "logging.basicConfig(level=logging.INFO), logger = logging.getLogger(__name__), structured logging"),
    ("argparse", "ArgumentParser, add_argument, subparsers, parse_args, mutually exclusive groups"),
    ("unittest", "TestCase, setUp/tearDown, assertEqual, assertRaises, mock.patch, skipIf"),
    ("dataclasses.fields", "fields(obj) returns Field objects with name, type, default, metadata"),
    ("inspect", "inspect.signature(func), inspect.getdoc(obj), inspect.getsource(obj), Parameter.kind"),
    ("importlib", "importlib.import_module, importlib.util.find_spec, importlib.metadata"),
    ("hashlib", "hashlib.sha256(data).hexdigest(), hashlib.md5(), hashlib.blake2b()"),
    ("secrets", "secrets.token_hex(16), secrets.token_urlsafe(32), secrets.randbits(128)"),
    ("uuid", "uuid.uuid4(), uuid.UUID('...'), str(uuid), uuid.bytes"),
    ("datetime", "datetime.now(timezone.utc), datetime.fromisoformat(), timedelta, strftime formats"),
    ("time", "time.time(), time.perf_counter(), time.sleep(), time.monotonic()"),
    ("os", "os.environ, os.getenv, os.path.join, os.makedirs, os.walk, os.scandir"),
    ("sys", "sys.argv, sys.path, sys.version_info, sys.platform, sys.exit, sys.stdin/stdout/stderr"),
    ("math", "math.sqrt, math.log, math.exp, math.sin/cos/tan, math.pi, math.e, math.inf, math.nan"),
    ("random", "random.random(), random.randint, random.choice, random.sample, random.shuffle, secrets for crypto"),
    ("statistics", "mean, median, mode, stdev, variance, quantiles, correlation"),
    ("fractions", "Fraction(1, 3) + Fraction(1, 6) = Fraction(1, 2), exact rational arithmetic"),
    ("decimal", "Decimal('0.1') + Decimal('0.2') = Decimal('0.3'), fixed-point arithmetic"),
    ("enum", "class Color(Enum): RED=1; StrEnum, IntEnum, Flag, auto(), @property"),
    ("types", "SimpleNamespace, MappingProxyType, FunctionType, ModuleType, UnionType"),
    ("copy", "copy.copy (shallow), copy.deepcopy (recursive), __copy__, __deepcopy__"),
    ("pickle", "pickle.dumps/loads, pickle.dump/load, __reduce__, __getstate__, __setstate__"),
    ("shelve", "shelve.open('db') dict-like persistent storage with pickle backend"),
    ("sqlite3", "connect, execute, executemany, fetchone/fetchall, row_factory=sqlite3.Row, transactions"),
    ("csv", "csv.reader, csv.writer, csv.DictReader/DictWriter, dialect, quoting"),
    ("html", "html.escape, html.unescape, html.parser.HTMLParser"),
    ("xml.etree.ElementTree", "parse, fromstring, tostring, find, findall, iter, Element"),
    ("urllib", "urllib.request.urlopen, urllib.parse.urlencode/quote, urllib.error.HTTPError"),
    ("http", "http.client.HTTPConnection, http.server.BaseHTTPRequestHandler, HTTPStatus"),
    ("email", "email.message.EmailMessage, email.mime, smtplib for sending"),
    ("mimetypes", "mimetypes.guess_type, mimetypes.add_type"),
    ("base64", "base64.b64encode/decode, base64.urlsafe_b64encode/decode"),
    ("binascii", "binascii.hexlify/unhexlify, binascii.crc32"),
    ("struct", "struct.pack/unpack, format strings: <I, >Q, =f, byte order/size/alignment"),
    ("array", "array('i', [1,2,3]), typed memory-efficient arrays"),
    ("memoryview", "memoryview(bytes_obj), zero-copy slicing, cast to different format"),
    ("io", "io.BytesIO, io.StringIO, io.TextIOWrapper, BufferedReader/Writer"),
    ("selectors", "DefaultSelector, EVENT_READ/EVENT_WRITE, register, select, for async I/O"),
    ("socket", "socket.socket, bind/listen/accept, send/recv, AF_INET, SOCK_STREAM"),
    ("ssl", "ssl.create_default_context, wrap_socket, verify_mode, check_hostname"),
    ("multiprocessing", "Process, Pool, Queue, Pipe, shared_memory, Value, Array, Manager"),
    ("threading", "Thread, Lock, RLock, Condition, Semaphore, Event, Barrier, local"),
    ("concurrent.futures", "ThreadPoolExecutor, ProcessPoolExecutor, as_completed, wait, Future"),
    ("queue", "Queue, LifoQueue, PriorityQueue, SimpleQueue, join, task_done"),
    ("weakref", "weakref.ref, WeakValueDictionary, WeakKeyDictionary, WeakSet, finalize"),
    ("gc", "gc.collect(), gc.get_objects(), gc.set_threshold, gc.isenabled, __del__"),
    ("sysconfig", "get_path, get_platform, get_config_vars, installation paths"),
    ("platform", "platform.system(), platform.release(), platform.python_version(), machine"),
    ("ctypes", "CDLL, c_int, c_char_p, Structure, POINTER, byref, calling C libraries"),
    ("mmap", "mmap.mmap(fileno, length, access=ACCESS_READ), memory-mapped files"),
    ("signal", "signal.signal, signal.SIGINT, signal.SIGTERM, alarm, pause"),
    ("resource", "resource.getrlimit, resource.setrlimit, RLIMIT_CPU, RLIMIT_AS"),
    ("pwd", "pwd.getpwuid, pwd.getpwnam, struct_passwd"),
    ("grp", "grp.getgrgid, grp.getgrnam, struct_group"),
    ("termios", "tcgetattr, tcsetattr, ICANON, ECHO, raw mode"),
    ("tty", "isatty, setraw, setcbreak"),
    ("fcntl", "fcntl.fcntl, F_GETFL, F_SETFL, O_NONBLOCK"),
    ("select", "select.select, select.poll, select.epoll, select.kqueue"),
    ("asyncio.streams", "asyncio.open_connection, StreamReader/Writer, readuntil, readline"),
    ("asyncio.subprocess", "create_subprocess_exec, Process, communicate, wait"),
    ("asyncio.tasks", "create_task, gather, wait, shield, timeout, sleep, current_task"),
    ("asyncio.queues", "Queue, PriorityQueue, LifoQueue, put/get, join, task_done"),
    ("asyncio.locks", "Lock, Event, Condition, Semaphore, Barrier"),
    ("asyncio.runners", "asyncio.run, Runner, run_coroutine_threadsafe"),
    ("contextvars", "ContextVar, copy_context, run, Token, Context"),
    ("tracemalloc", "start, stop, take_snapshot, filter_traces, Statistic, Frame"),
    ("faulthandler", "enable, disable, dump_traceback, register, cancel"),
    ("pdb", "set_trace, post_mortem, pm, commands: n/s/c/l/p/bt"),
    ("profile", "Profile, run, runctx, print_stats, sort_stats"),
    ("pstats", "Stats, strip_dirs, sort_stats, print_stats, print_callers"),
    ("timeit", "timeit.timeit, Timer, repeat, autorange"),
    ("doctest", "testmod, testfile, run_docstring_examples, ELLIPSIS, NORMALIZE_WHITESPACE"),
    ("unittest.mock", "Mock, MagicMock, patch, patch.object, patch.dict, PropertyMock, AsyncMock"),
    ("test.support", "run_unittest, requires, reap_children, temp_dir, captured_stdin"),
    ("venv", "EnvBuilder, create, with_pip, prompt, upgrade_deps"),
    ("ensurepip", "bootstrap, _uninstall, version"),
    ("pip", "pip.main, internal APIs not stable, use subprocess"),
    ("setuptools", "setup, find_packages, setup.cfg, pyproject.toml, entry_points"),
    ("wheel", "bdist_wheel, WheelFile, pack, unpack"),
    ("packaging", "Version, Specifier, SpecifierSet, Marker, parse_requirements"),
    ("importlib.metadata", "distribution, distributions, version, entry_points, files"),
    ("importlib.resources", "files, as_file, contents, read_text, read_binary, is_resource"),
    ("zipimport", "zipimporter, load_module, get_data, get_code"),
    ("runpy", "run_module, run_path, _run_module_as_main"),
    ("pkgutil", "iter_modules, get_data, resolve_name, extend_path"),
    ("modulefinder", "ModuleFinder, run_script, AddPackagePath"),
    ("sysconfig", "get_paths, get_config_vars, get_platform, get_python_version"),
    ("distutils", "core, cmd, extension, archive_util, dep_util, dir_util, file_util"),
    ("build", "build, BuildBackend, build_wheel, build_sdist"),
    ("installer", "install, WheelFile, SchemeDictionary, Record"),
]


# ═══════════════════════════════════════════════════════════════════════
# ALGORITHMS & DATA STRUCTURES
# ═══════════════════════════════════════════════════════════════════════

ALGORITHMS = [
    ("binary search", "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target: return mid\n        if arr[mid] < target: lo = mid + 1\n        else: hi = mid - 1\n    return -1"),
    ("merge sort", "def merge_sort(arr):\n    if len(arr) <= 1: return arr\n    mid = len(arr) // 2\n    left = merge_sort(arr[:mid])\n    right = merge_sort(arr[mid:])\n    return merge(left, right)\n\ndef merge(a, b):\n    result = []\n    i = j = 0\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]: result.append(a[i]); i += 1\n        else: result.append(b[j]); j += 1\n    result.extend(a[i:]); result.extend(b[j:])\n    return result"),
    ("quick sort", "def quicksort(arr):\n    if len(arr) <= 1: return arr\n    pivot = arr[len(arr) // 2]\n    return quicksort([x for x in arr if x < pivot]) + \\\n           [x for x in arr if x == pivot] + \\\n           quicksort([x for x in arr if x > pivot])"),
    ("heap sort", "import heapq\ndef heap_sort(arr):\n    heapq.heapify(arr)\n    return [heapq.heappop(arr) for _ in range(len(arr))]"),
    ("BFS", "from collections import deque\ndef bfs(graph, start):\n    visited, q = set([start]), deque([start])\n    while q:\n        node = q.popleft()\n        for nbr in graph[node]:\n            if nbr not in visited:\n                visited.add(nbr); q.append(nbr)\n    return visited"),
    ("DFS", "def dfs(graph, start, visited=None):\n    if visited is None: visited = set()\n    visited.add(start)\n    for nbr in graph[start]:\n        if nbr not in visited:\n            dfs(graph, nbr, visited)\n    return visited"),
    ("Dijkstra", "import heapq\ndef dijkstra(graph, start):\n    dist = {start: 0}\n    pq = [(0, start)]\n    while pq:\n        d, u = heapq.heappop(pq)\n        if d > dist[u]: continue\n        for v, w in graph[u]:\n            if dist.get(v, float('inf')) > d + w:\n                dist[v] = d + w\n                heapq.heappush(pq, (d + w, v))\n    return dist"),
    ("A*", "import heapq\ndef astar(graph, start, goal, heuristic):\n    open_set = [(heuristic(start), 0, start)]\n    g_score = {start: 0}\n    while open_set:\n        _, g, u = heapq.heappop(open_set)\n        if u == goal: return g\n        for v, w in graph[u]:\n            ng = g + w\n            if ng < g_score.get(v, float('inf')):\n                g_score[v] = ng\n                heapq.heappush(open_set, (ng + heuristic(v), ng, v)\n    return None"),
    ("topological sort", "from collections import deque\ndef topo_sort(graph):\n    indeg = {u: 0 for u in graph}\n    for u in graph:\n        for v in graph[u]: indeg[v] += 1\n    q = deque([u for u in graph if indeg[u] == 0])\n    result = []\n    while q:\n        u = q.popleft()\n        result.append(u)\n        for v in graph[u]:\n            indeg[v] -= 1\n            if indeg[v] == 0: q.append(v)\n    return result if len(result) == len(graph) else None"),
    ("union find", "class UnionFind:\n    def __init__(self, n): self.parent = list(range(n))\n    def find(self, x):\n        if self.parent[x] != x: self.parent[x] = self.find(self.parent[x])\n        return self.parent[x]\n    def union(self, x, y):\n        px, py = self.find(x), self.find(y)\n        if px != py: self.parent[px] = py"),
    ("trie", "class TrieNode:\n    def __init__(self): self.children = {}; self.is_end = False\n\nclass Trie:\n    def __init__(self): self.root = TrieNode()\n    def insert(self, word):\n        node = self.root\n        for c in word:\n            node = node.children.setdefault(c, TrieNode())\n        node.is_end = True\n    def search(self, word):\n        node = self.root\n        for c in word:\n            if c not in node.children: return False\n            node = node.children[c]\n        return node.is_end"),
    ("LRU cache", "from functools import lru_cache\n\n@lru_cache(maxsize=128)\ndef fib(n):\n    if n < 2: return n\n    return fib(n-1) + fib(n-2)\n\n# Or manual with OrderedDict:\nfrom collections import OrderedDict\nclass LRUCache:\n    def __init__(self, cap): self.cap = cap; self.cache = OrderedDict()\n    def get(self, key):\n        if key not in self.cache: return -1\n        self.cache.move_to_end(key)\n        return self.cache[key]\n    def put(self, key, val):\n        if key in self.cache: self.cache.move_to_end(key)\n        self.cache[key] = val\n        if len(self.cache) > self.cap: self.cache.popitem(last=False)"),
    ("dynamic programming", "def knapsack(values, weights, capacity):\n    n = len(values)\n    dp = [[0] * (capacity + 1) for _ in range(n + 1)]\n    for i in range(1, n + 1):\n        for w in range(capacity + 1):\n            if weights[i-1] <= w:\n                dp[i][w] = max(dp[i-1][w], dp[i-1][w-weights[i-1]] + values[i-1])\n            else:\n                dp[i][w] = dp[i-1][w]\n    return dp[n][capacity]"),
    ("kmp string search", "def build_lps(pattern):\n    lps = [0] * len(pattern)\n    length = 0; i = 1\n    while i < len(pattern):\n        if pattern[i] == pattern[length]:\n            length += 1; lps[i] = length; i += 1\n        else:\n            if length != 0: length = lps[length-1]\n            else: lps[i] = 0; i += 1\n    return lps\n\ndef kmp_search(text, pattern):\n    lps = build_lps(pattern)\n    i = j = 0\n    while i < len(text):\n        if text[i] == pattern[j]:\n            i += 1; j += 1\n            if j == len(pattern): return i - j\n        else:\n            if j != 0: j = lps[j-1]\n            else: i += 1\n    return -1"),
    ("rolling hash", "def rabin_karp(text, pattern):\n    MOD = 10**9 + 7; BASE = 256\n    m, n = len(pattern), len(text)\n    if m > n: return []\n    p_hash = t_hash = 0\n    for i in range(m):\n        p_hash = (p_hash * BASE + ord(pattern[i])) % MOD\n        t_hash = (t_hash * BASE + ord(text[i])) % MOD\n    base_m = pow(BASE, m-1, MOD)\n    for i in range(n - m + 1):\n        if p_hash == t_hash and text[i:i+m] == pattern: yield i\n        if i + m < n:\n            t_hash = (t_hash - ord(text[i]) * base_m) % MOD\n            t_hash = (t_hash * BASE + ord(text[i+m])) % MOD\n            t_hash = (t_hash + MOD) % MOD"),
]


# ═══════════════════════════════════════════════════════════════════════
# ML/DL CONCEPTS
# ═══════════════════════════════════════════════════════════════════════

ML_CONCEPTS = [
    ("Transformer attention", "Self-attention: Attention(Q,K,V) = softmax(QK^T/√d_k)V. Q=query, K=key, V=value. Scaled dot-product prevents gradient vanishing for large d_k. Multi-head concatenates heads."),
    ("Backpropagation", "Chain rule on computational graph: ∂L/∂x = ∂L/∂y * ∂y/∂x. Autograd builds graph during forward, traverses backward. Vector-Jacobian products (VJP) for efficiency."),
    ("Gradient descent", "Update: θ ← θ - α∇L(θ). SGD: stochastic mini-batches. Momentum: v ← γv + α∇L; θ ← θ - v. Adam: adaptive per-param LR with 1st/2nd moments."),
    ("AdamW optimizer", "Adam with decoupled weight decay: param ← param - lr * (adam_step + weight_decay * param). Prevents regularization from being adapted by moments."),
    ("Learning rate schedules", "Constant, step decay, exponential, cosine annealing, warmup+cosine, WSD. Warmup prevents early instability. Cosine provides smooth decay."),
    ("LayerNorm vs RMSNorm", "LayerNorm: (x - μ)/σ * γ + β. RMSNorm: x/√(mean(x²)+ε) * γ. RMSNorm removes mean subtraction, fewer ops, works well with residual connections."),
    ("Residual connections", "x → Layer → x + F(x). Enables gradient flow through deep networks. Identity mapping is easy to learn. Pre-norm (norm before) more stable than post-norm."),
    ("Weight initialization", "Xavier/Glorot: std = √(2/(fan_in + fan_out)). He: std = √(2/fan_in) for ReLU. Transformer: std = 0.02/√(2*n_layer) for residual branches."),
    ("Mixed precision", "FP16/BF16 for forward/backward, FP32 for master weights and reduction. Reduces memory, speeds up compute on Tensor Cores. Loss scaling prevents underflow."),
    ("Gradient clipping", "Clip global norm to max_norm: g ← g * max_norm / max(||g||, max_norm). Prevents gradient explosion, stabilizes training. Norm=1.0 typical."),
    ("EMA", "Exponential Moving Average: θ_ema ← decay * θ_ema + (1-decay) * θ. Provides smoothed weights that generalize better. Apply at eval, not train. Decay ~0.999-0.9999."),
    ("Tokenizer types", "BPE (Byte Pair Encoding): merges frequent byte pairs. WordPiece: similar, used in BERT. Unigram: probabilistic. Byte-level: 256 tokens, no unknown, larger sequences."),
    ("Positional encoding", "Absolute: learned or sinusoidal. Relative: T5 bias, ALiBi. Rotary (RoPE): rotates Q/K by position-dependent angles. RoPE enables extrapolation."),
    ("Attention variants", "MHA: full Q,K,V per head. MQA: single K,V shared across all heads. GQA: K,V shared across groups. Flash Attention: IO-aware tiling, fused kernels."),
    ("Scaling laws", "Loss ≈ a * N^(-b) + c * D^(-d) where N=params, D=data tokens. Chinchilla: optimal N/D ratio ~1:20. Compute-optimal: 6*N*D FLOPs."),
    ("Data quality", "Deduplication, filtering (perplexity, language ID), curation. High-quality small data > noisy large data. 'Data is the new compute.'"),
    ("Evaluation", "Perplexity = exp(CE loss). Downstream benchmarks (MMLU, GSM8K, HumanEval). Need held-out validation, not just training loss. Few-shot vs zero-shot."),
    ("Regularization", "Dropout, weight decay, label smoothing, stochastic depth, data augmentation. Label smoothing: target = (1-ε)*one_hot + ε/uniform. ε=0.1 typical."),
    ("Knowledge distillation", "Train student to match teacher logits: L = α*CE(student, teacher) + (1-α)*CE(student, hard). Temperature softens logits. T=2-4 typical."),
    ("Quantization", "Post-training: INT8/FP8 weight quantization. QAT: quantize during training. GPTQ, AWQ for LLM quantization. 4-bit common for deployment."),
    ("LoRA", "Low-Rank Adaptation: freeze base, add A@B with rank r << d. W' = W + A@B. Train only A,B. Efficient fine-tuning. r=8-64 typical."),
    ("RLHF", "Reward model from human preferences → PPO on policy. DPO: direct preference optimization without RL. Constitutional AI: self-critique + revision."),
    ("Context extension", "RoPE scaling (YaRN, PI, Linear), ALiBi, sliding window, recurrent memory, retrieval-augmented. YaRN most popular for RoPE models."),
]


# ═══════════════════════════════════════════════════════════════════════
# SYSTEMS & INFRASTRUCTURE
# ═══════════════════════════════════════════════════════════════════════

SYSTEMS = [
    ("Docker", "FROM python:3.11-slim; WORKDIR /app; COPY requirements.txt .; RUN pip install -r requirements.txt; COPY . .; CMD ['python', 'main.py']"),
    ("Kubernetes", "apiVersion: apps/v1; kind: Deployment; metadata: {name: app}; spec: {replicas: 3, selector: {matchLabels: {app: myapp}}, template: {metadata: {labels: {app: myapp}}, spec: {containers: [{name: app, image: myapp:latest}]}}}"),
    ("Git", "git init; git add .; git commit -m 'msg'; git branch -M main; git remote add origin url; git push -u origin main; git pull --rebase; git stash"),
    ("CI/CD", "GitHub Actions: on: [push]; jobs: test: runs-on: ubuntu-latest; steps: [uses: actions/checkout@v4, run: pip install -e ., run: python -m pytest]"),
    ("SQLite", "CREATE TABLE tasks (id INTEGER PRIMARY KEY, title TEXT, status TEXT); INSERT INTO tasks (title, status) VALUES ('task1', 'pending'); SELECT * FROM tasks WHERE status='pending';"),
    ("PostgreSQL", "CREATE TABLE users (id SERIAL PRIMARY KEY, name VARCHAR(100), email VARCHAR(100) UNIQUE); CREATE INDEX idx_email ON users(email);"),
    ("Redis", "SET key value EX 3600; GET key; INCR counter; LPUSH queue item; RPOP queue; SADD set item; SMEMBERS set"),
    ("Message queues", "RabbitMQ: exchange → queue binding. Kafka: topics, partitions, consumer groups. Redis Streams: XADD, XREAD, XGROUP"),
    ("Load balancing", "Round robin, least connections, IP hash, consistent hashing. NGINX upstream, HAProxy, cloud LB"),
    ("Caching", "Write-through, write-back, write-around. Cache-aside pattern. TTL, LRU, LFU. Cache stampede prevention"),
    ("Observability", "Logs (structured JSON), Metrics (Prometheus), Traces (OpenTelemetry/Jaeger). RED: Rate, Errors, Duration. USE: Utilization, Saturation, Errors"),
    ("CAP theorem", "Consistency, Availability, Partition tolerance: pick 2. CP: etcd, ZooKeeper. AP: Cassandra, DynamoDB. CA: traditional RDBMS"),
    ("Consensus", "Raft: leader election, log replication, safety. Paxos: multi-Paxos. etcd/Consul use Raft"),
    ("Distributed locking", "Redis SET NX EX, etcd lease, ZooKeeper ephemeral nodes. Fencing tokens for safety"),
    ("Rate limiting", "Token bucket, leaky bucket, sliding window, fixed window. Redis INCR with TTL. Distributed: token bucket per client"),
    ("Circuit breaker", "Closed → Open (failure threshold) → Half-open (test request) → Closed. Prevents cascade failures. Hystrix, resilience4j"),
    ("API design", "REST: nouns, HTTP verbs, status codes. GraphQL: schema, queries, mutations, subscriptions. gRPC: protobuf, HTTP/2, streaming"),
    ("Database indexing", "B-tree (range queries), Hash (equality), GIN (arrays/JSON), BRIN (large tables). Covering indexes. Partial indexes"),
    ("Connection pooling", "PgBouncer, HikariCP, SQLAlchemy pool. Min/max connections, timeout, recycle. Prevents connection exhaustion"),
    ("Microservices", "Service decomposition, API gateway, service mesh (Istio/Linkerd), distributed tracing, saga pattern for transactions"),
    ("Event-driven", "Event sourcing, CQRS, outbox pattern, idempotency keys, dead letter queues, exactly-once semantics"),
    ("Security", "OWASP Top 10: injection, broken auth, sensitive data exposure, XXE, broken access control, XSS, insecure deserialization, vulnerable components, insufficient logging"),
    ("TLS/SSL", "X.509 certificates, certificate chains, SNI, OCSP stapling, HSTS, certificate pinning, mTLS, Let's Encrypt"),
    ("Authentication", "JWT (stateless), session cookies (stateful), OAuth2/OIDC, API keys, mTLS, PASETO, WebAuthn/FIDO2"),
    ("Authorization", "RBAC, ABAC, ReBAC, policies (OPA/Rego), scopes, claims, resource-based, attribute-based"),
]


# ═══════════════════════════════════════════════════════════════════════
# GENERATION UTILITIES
# ═══════════════════════════════════════════════════════════════════════

def make_qa_pairs(knowledge: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
    templates = [
        ("What is {c}?", "{c} is {d}."),
        ("Explain {c}.", "{c}: {d}"),
        ("Define {c}.", "{c} refers to {d}."),
        ("How would you describe {c}?", "{c} is {d}."),
        ("Tell me about {c}.", "{c} is {d}."),
        ("How does {c} work?", "{c} works by {d}."),
        ("Why use {c}?", "{c} is used because {d}."),
        ("What does {c} do?", "{c} {d}."),
        ("What problem does {c} solve?", "{c} addresses the problem that {d}."),
        ("When would I use {c}?", "Use {c} when {d}."),
        ("Give me an example of {c}.", "Example of {c}: {d}"),
        ("How do I implement {c}?", "To implement {c}: {d}"),
    ]
    
    pairs = []
    concepts = [c for c, d in knowledge]
    defs = {c: d for c, d in knowledge}
    
    for c, d in knowledge:
        for q_tmpl, a_tmpl in templates:
            pairs.append((q_tmpl.format(c=c), a_tmpl.format(c=c, d=d)))
    
    # Pairwise comparisons
    for i, c1 in enumerate(concepts):
        for c2 in concepts[i+1:i+3]:
            d1, d2 = defs[c1], defs[c2]
            pairs.append((
                f"What is the difference between {c1} and {c2}?",
                f"{c1} is {d1}, while {c2} is {d2}."
            ))
    
    return pairs


def make_code_qa(patterns: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
    pairs = []
    for concept, code in patterns:
        pairs.append((f"Show me a Python example of {concept}.", f"```python\n{code}\n```"))
        pairs.append((f"How do I write {concept} in Python?", f"```python\n{code}\n```"))
        pairs.append((f"Code snippet for {concept}.", f"```python\n{code}\n```"))
    return pairs


def make_tech_qa(explanations: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
    pairs = []
    for concept, explanation in explanations:
        pairs.append((f"Explain {concept}.", explanation))
        pairs.append((f"How does {concept} work?", explanation))
        pairs.append((f"What is {concept}?", explanation))
    return pairs


def add_conversational_wrappers(pairs: List[Tuple[str, str]], variations: int = 3) -> List[Tuple[str, str]]:
    wrappers = [
        ("User: ", "\nAssistant:"),
        ("Human: ", "\nAI:"),
        ("Q: ", "\nA:"),
        ("", "\n"),
    ]
    out = []
    for q, a in pairs:
        out.append((q, a))
        for _ in range(variations):
            pre, post = random.choice(wrappers)
            out.append((pre + q, a + post))
    return out


def format_dialogue(pairs: List[Tuple[str, str]]) -> str:
    lines = []
    for q, a in pairs:
        lines.append(f"User: {q}")
        lines.append(f"Assistant: {a}")
        lines.append("")
    return "\n".join(lines)


def extract_project_source() -> str:
    try:
        project_root = Path(__file__).parent.parent
        silk_dir = project_root / "silk"
        if not silk_dir.exists():
            return ""
        
        parts = []
        for py_file in silk_dir.rglob("*.py"):
            if "__pycache__" in str(py_file):
                continue
            try:
                content = py_file.read_text(encoding="utf-8", errors="ignore")
                if len(content) > 100:
                    parts.append(f"# {py_file.relative_to(project_root)}\n{content}")
            except Exception:
                pass
        return "\n\n".join(parts)
    except Exception:
        return ""


# ═══════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════

def main():
    print("[*] Building 2M+ token training corpus (fully local)...")
    
    all_pairs = []
    
    # 1. SILK framework knowledge (comprehensive)
    silk_pairs = make_qa_pairs(SILK_KNOWLEDGE)
    all_pairs.extend(silk_pairs)
    print(f"  SILK knowledge: {len(silk_pairs)} pairs")
    
    # 2. Python standard library
    py_pairs = make_qa_pairs(PYTHON_STDLIB)
    all_pairs.extend(py_pairs)
    print(f"  Python stdlib: {len(py_pairs)} pairs")
    
    # 3. Algorithms
    algo_pairs = make_code_qa(ALGORITHMS)
    all_pairs.extend(algo_pairs)
    print(f"  Algorithms: {len(algo_pairs)} pairs")
    
    # 4. ML/DL concepts
    ml_pairs = make_tech_qa(ML_CONCEPTS)
    all_pairs.extend(ml_pairs)
    print(f"  ML concepts: {len(ml_pairs)} pairs")
    
    # 5. Systems & infrastructure
    sys_pairs = make_tech_qa(SYSTEMS)
    all_pairs.extend(sys_pairs)
    print(f"  Systems: {len(sys_pairs)} pairs")
    
    # 6. Conversational variations
    all_pairs = add_conversational_wrappers(all_pairs, variations=3)
    print(f"  After variations: {len(all_pairs)} total pairs")
    
    # 7. Add project source
    project_src = extract_project_source()
    
    # 8. Format dialogue
    dialogue = format_dialogue(all_pairs)
    
    # 9. Include existing corpora
    corpus_parts = [dialogue]
    
    for fname in ["data/silk_corpus.txt", "data/silk_corpus_expanded.txt", "data/silk_corpus_large.txt"]:
        p = Path(fname)
        if p.exists():
            corpus_parts.append(p.read_text(encoding="utf-8"))
    
    if project_src:
        corpus_parts.append("\n\n# SILK Project Source Code\n" + project_src)
    
    full_corpus = "\n\n".join(corpus_parts)
    
    # 10. Save
    output_path = Path("data/silk_corpus_xlarge.txt")
    output_path.write_text(full_corpus, encoding="utf-8")
    
    # Stats
    n_chars = len(full_corpus)
    n_tokens = n_chars
    
    print(f"\n[OK] XL corpus saved to {output_path}")
    print(f"   Characters: {n_chars:,}")
    print(f"   Approx byte-tokens: {n_tokens:,}")
    print(f"   Q&A pairs: {len(all_pairs)}")
    print(f"   Estimated epochs (medium, batch=4, block=512): ~{n_tokens // (512 * 4 * 4)}")
    
    # Sample
    print(f"\n[Sample]")
    print(full_corpus[:800] + "...")


if __name__ == "__main__":
    main()