"""Проверка и скачивание выпусков ML IDE с GitHub."""
from __future__ import annotations

import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import tempfile
import urllib.error
import urllib.parse
import urllib.request

REPO = "Serzh2000/ML-IDE"
API = f"https://api.github.com/repos/{REPO}/releases/latest"
PAGE = f"https://github.com/{REPO}/releases/latest"
MANIFEST = PAGE + "/download/update.json"
_DOWNLOAD_ROOT = f"https://github.com/{REPO}/releases/download"
_RELEASE_TAG = re.compile(r"v([0-9]+(?:\.[0-9]+){1,3})")
_SHA256 = re.compile(r"sha256:[0-9a-f]{64}", flags=re.IGNORECASE | re.ASCII)
_DOWNLOAD_HOSTS = frozenset({
    "github.com", "api.github.com", "release-assets.githubusercontent.com", "objects.githubusercontent.com",
    "github-releases.githubusercontent.com",
})
_CHUNK_BYTES = 1024 * 1024
_MAX_METADATA_BYTES = 4 * 1024 * 1024


class DownloadCancelled(RuntimeError):
    """The update download was stopped before the destination was replaced."""


def _github_https(url):
    if not isinstance(url, str):
        return False
    try:
        address = urllib.parse.urlsplit(url)
        return (address.scheme == "https" and address.hostname in _DOWNLOAD_HOSTS and address.port in (None, 443)
                and address.username is None and address.password is None and not address.fragment)
    except (TypeError, ValueError):
        return False


class _GitHubRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not _github_https(newurl):
            raise urllib.error.URLError("Перенаправление за пределы GitHub отклонено.")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_github_open = urllib.request.build_opener(_GitHubRedirect()).open


def _digest(value):
    return value.lower() if isinstance(value, str) and _SHA256.fullmatch(value) else None


def parse_version(s: str) -> tuple:
    nums = re.findall(r"\d+", s.split("-")[0])
    return tuple(int(x) for x in nums[:4]) or (0,)


def is_newer(current: str, latest: str) -> bool:
    a, b = parse_version(current), parse_version(latest)
    n = max(len(a), len(b))
    return b + (0,) * (n - len(b)) > a + (0,) * (n - len(a))


def _release_history(value):
    if not isinstance(value, list):
        return []
    return [
        {"tag": item["tag"], "body": item["body"].strip()}
        for item in value
        if (isinstance(item, dict) and isinstance(item.get("tag"), str) and _RELEASE_TAG.fullmatch(item["tag"])
            and isinstance(item.get("body"), str) and item["body"].strip())
    ]


def _read_release_metadata(url, timeout, opener):
    headers = {"User-Agent": "mlide-update-check", "Cache-Control": "no-cache",
               "Accept": "application/json" if url == MANIFEST else "application/vnd.github+json"}
    request = urllib.request.Request(url, headers=headers)
    with opener(request, timeout=timeout) as response:
        final_url = getattr(response, "geturl", None)
        if final_url is not None and not _github_https(final_url()):
            raise urllib.error.URLError("Перенаправление за пределы GitHub отклонено.")
        if getattr(response, "status", 200) != 200:
            raise ValueError("Неверные метаданные выпуска ML IDE.")
        raw = response.read(_MAX_METADATA_BYTES + 1)
    if len(raw) > _MAX_METADATA_BYTES:
        raise ValueError("Неверные метаданные выпуска ML IDE.")
    data = json.loads(raw)
    if not isinstance(data, dict) or not isinstance(data.get("tag_name"), str):
        raise ValueError("Неверные метаданные выпуска ML IDE.")
    assets = data.get("assets") or []
    if not isinstance(assets, list):
        raise ValueError("Неверные метаданные выпуска ML IDE.")
    tag = data["tag_name"]
    tag_page = f"https://github.com/{REPO}/releases/tag/{urllib.parse.quote(tag, safe='')}"
    latest = {
        "tag": tag, "name": data["name"] if isinstance(data.get("name"), str) and data["name"] else tag,
        "url": tag_page if data.get("html_url") == tag_page else PAGE,
        "body": data["body"] if isinstance(data.get("body"), str) else "",
        "assets": [{"name": a.get("name"), "url": a.get("browser_download_url"), "size": a.get("size", 0),
                    "digest": _digest(a.get("digest"))}
                   for a in assets if isinstance(a, dict) and a.get("state", "uploaded") == "uploaded"],
    }
    history = _release_history(data.get("history"))
    if history:
        latest["history"] = history
    return latest


def fetch_latest(timeout: float = 10.0, opener=None) -> dict:
    """Возвращает {tag, name, url, body, assets:[{name,url,size,digest}]}."""
    opener = opener or _github_open
    try:
        latest = _read_release_metadata(MANIFEST, timeout, opener)
        if select_asset(latest) is not None:
            return latest
    except (OSError, ValueError, http.client.HTTPException):
        pass
    return _read_release_metadata(API, timeout, opener)


def check(current: str, fetch=fetch_latest) -> dict:
    """{'status': 'new'|'current'|'error', 'latest': {...}, 'error': str}"""
    try:
        latest = fetch()
        if not is_newer(current, latest["tag"]):
            return {"status": "current", "latest": latest}
        history = {entry["tag"]: entry["body"] for entry in _release_history(latest.get("history"))
                   if is_newer(current, entry["tag"]) and not is_newer(latest["tag"], entry["tag"])}
        if history:
            if isinstance(latest.get("body"), str) and latest["body"].strip():
                history.setdefault(latest["tag"], latest["body"].strip())
            sections = [f"## {tag}\n\n{history[tag]}" for tag in sorted(history, key=parse_version, reverse=True)]
            latest = {**latest, "body": "\n\n".join(sections)}
    except Exception as e:  # noqa
        return {"status": "error", "error": f"{type(e).__name__}: {e}"}
    return {"status": "new", "latest": latest}


def _asset_name(tag, portable):
    match = _RELEASE_TAG.fullmatch(tag) if isinstance(tag, str) else None
    if match is None:
        return None
    suffix = "portable.zip" if portable else "setup.exe"
    return f"ML-IDE-{match[1]}-{suffix}"


def _validated_asset(tag, asset, portable):
    name = _asset_name(tag, portable)
    if name is None or not isinstance(asset, dict) or asset.get("name") != name:
        return None
    url = f"{_DOWNLOAD_ROOT}/{tag}/{name}"
    digest, size = _digest(asset.get("digest")), asset.get("size")
    if asset.get("url") != url or digest is None or type(size) is not int or size <= 0:
        return None
    return {"name": name, "url": url, "size": size, "digest": digest}


def select_asset(latest, *, portable=False):
    """Select the canonical Windows asset with both a size and a SHA-256 digest."""
    for candidate in latest.get("assets") or ():
        asset = _validated_asset(latest.get("tag"), candidate, portable)
        if asset is not None:
            return asset
    return None


def _check_download_cancelled(cancel):
    if cancel is not None and cancel():
        raise DownloadCancelled("Скачивание обновления отменено.")


def _listed_asset(latest, asset):
    for portable in (False, True):
        candidate = _validated_asset(latest.get("tag"), asset, portable)
        if candidate is not None and candidate == select_asset(latest, portable=portable):
            return candidate
    return None


def verify_update_stream(latest, asset, file, *, cancel=None) -> bool:
    """Verify an open installer file while its caller holds it against modification."""
    valid = _listed_asset(latest, asset)
    if valid is None:
        return False
    sha256 = hashlib.sha256()
    received = 0
    try:
        if os.fstat(file.fileno()).st_size != valid["size"]:
            return False
        while True:
            _check_download_cancelled(cancel)
            block = file.read(min(_CHUNK_BYTES, valid["size"] - received + 1))
            if not block:
                break
            received += len(block)
            if received > valid["size"]:
                return False
            sha256.update(block)
    except OSError:
        return False
    _check_download_cancelled(cancel)
    return received == valid["size"] and f"sha256:{sha256.hexdigest()}" == valid["digest"]


def verify_update(latest, asset, source, *, cancel=None) -> bool:
    """Recheck a previously downloaded update on disk."""
    try:
        with Path(source).open("rb") as file:
            return verify_update_stream(latest, asset, file, cancel=cancel)
    except OSError:
        return False


def download_update(latest, asset, destination, *, progress=None, cancel=None, timeout=30.0, opener=None) -> Path:
    """Stream and verify a release asset, then replace the destination atomically.

    The progress callback receives (downloaded_bytes, total_bytes).
    """
    valid = _listed_asset(latest, asset)
    if valid is None:
        raise ValueError("Файл обновления не соответствует выпуску или не содержит SHA-256.")
    destination = Path(destination).expanduser()
    request = urllib.request.Request(valid["url"], headers={
        "User-Agent": "mlide-update-download", "Accept": "application/octet-stream", "Accept-Encoding": "identity",
    })
    expected_size = valid["size"]
    sha256 = hashlib.sha256()
    temporary = None
    received = 0
    try:
        _check_download_cancelled(cancel)
        with (opener or _github_open)(request, timeout=timeout) as response:
            response_url = getattr(response, "geturl", None)
            if response_url is not None and not _github_https(response_url()):
                raise urllib.error.URLError("Перенаправление за пределы GitHub отклонено.")
            if getattr(response, "status", 200) != 200:
                raise ValueError("GitHub не вернул полный файл обновления.")
            length = getattr(response, "headers", {}).get("Content-Length")
            if length is not None and str(expected_size) != str(length).strip().lstrip("0"):
                raise ValueError("Размер загружаемого файла не соответствует выпуску.")
            _check_download_cancelled(cancel)
            # HTTPResponse.read1 returns after an available chunk, so cancellation can be checked
            # between receives even when a peer is slow to fill a full buffer.
            read_chunk = getattr(response, "read1", response.read)
            with tempfile.NamedTemporaryFile(mode="wb", prefix=".mlide-update-", suffix=".part",
                                             dir=destination.parent, delete=False) as file:
                temporary = Path(file.name)
                if progress is not None:
                    progress(0, expected_size)
                while True:
                    _check_download_cancelled(cancel)
                    block = read_chunk(min(_CHUNK_BYTES, expected_size - received + 1))
                    _check_download_cancelled(cancel)
                    if not block:
                        break
                    received += len(block)
                    if received > expected_size:
                        raise ValueError("Размер загружаемого файла не соответствует выпуску.")
                    file.write(block)
                    sha256.update(block)
                    if progress is not None:
                        progress(received, expected_size)
                if received != expected_size:
                    raise ValueError("Размер загружаемого файла не соответствует выпуску.")
                if f"sha256:{sha256.hexdigest()}" != valid["digest"]:
                    raise ValueError("Контрольная сумма SHA-256 файла обновления не совпадает.")
                file.flush()
                os.fsync(file.fileno())
        _check_download_cancelled(cancel)
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return destination
