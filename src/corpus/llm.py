import json
import os
import time
import urllib.error
import urllib.request

DEFAULT_OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
REQUEST_TIMEOUT = 300
RETRIES = 5
RETRY_SECONDS = 30
KEEP_ALIVE = "10m"
GENERATORS = ["llama3.1:8b", "qwen2.5:7b", "gemma2:9b", "mistral:7b"]

_server = {"url": DEFAULT_OLLAMA_URL}


def add_host_argument(parser):
    parser.add_argument("--ollama", default=DEFAULT_OLLAMA_URL, help="ollama server URL")


def set_url(url):
    _server["url"] = url.rstrip("/")


def generate(model, prompt, options, schema=None):
    body = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": options,
        "keep_alive": KEEP_ALIVE,
    }
    if schema is not None:
        body["format"] = schema
    started = time.time()
    reply = _post("/api/generate", body)
    seconds = time.time() - started
    return {
        "text": reply.get("response", ""),
        "seconds": round(seconds, 2),
        "eval_count": reply.get("eval_count", 0),
    }


def unload(model):
    _post("/api/generate", {"model": model, "prompt": "", "keep_alive": 0, "stream": False})


def short_name(model):
    return model.split(":")[0].replace(".", "")


def _post(path, body):
    for attempt in range(RETRIES):
        try:
            return _post_once(path, body)
        except (TimeoutError, ConnectionError, urllib.error.URLError) as error:
            if attempt == RETRIES - 1:
                raise
            print("ollama request failed, retrying:", error, flush=True)
            time.sleep(RETRY_SECONDS)


def _post_once(path, body):
    data = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(
        _server["url"] + path,
        data=data,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT) as response:
        return json.loads(response.read().decode("utf-8"))
