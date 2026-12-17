"""client of astra-media, the GPU service for heavy audio models (FILM_MEDIA_URL). Heavy compute never runs on the
sandbox CPUs: if the service is unreachable this fails instead of falling back."""
import json, os, uuid, urllib.request, urllib.error

URL = os.environ.get("FILM_MEDIA_URL", "http://10.100.0.1:8890").rstrip("/")


class MediaError(RuntimeError):
    pass


def _multipart(files, fields):
    b = uuid.uuid4().hex
    parts = []
    for k, v in (fields or {}).items():
        parts.append(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    for k, path in files:
        with open(path, "rb") as f:
            data = f.read()
        parts.append(f'--{b}\r\nContent-Disposition: form-data; name="{k}"; filename="{os.path.basename(path)}"\r\n'
                     f'Content-Type: application/octet-stream\r\n\r\n'.encode() + data + b"\r\n")
    parts.append(f"--{b}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={b}"


def call(endpoint, files=(), fields=None, timeout=1800):
    """POST to the service; returns parsed JSON or raw bytes"""
    body, ctype = _multipart(files, fields)
    req = urllib.request.Request(f"{URL}/{endpoint}", data=body, headers={"Content-Type": ctype}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = r.read()
            return json.loads(data) if r.headers.get("Content-Type", "").startswith("application/json") else data
    except urllib.error.HTTPError as e:
        raise MediaError(f"astra-media {endpoint}: HTTP {e.code}: {e.read()[:300].decode(errors='replace')}")
    except (urllib.error.URLError, OSError) as e:
        raise MediaError(f"astra-media is unreachable at {URL} ({e}); heavy audio work runs only there (GPU), "
                         f"never on this sandbox's CPUs: try again in a few minutes")


def health():
    try:
        with urllib.request.urlopen(f"{URL}/health", timeout=10) as r:
            return json.loads(r.read())
    except Exception as e:
        return {"ok": False, "error": str(e)}
