"""Verify release asset selection, integrity, cancellation and atomic writes."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
from urllib.error import HTTPError, URLError
from urllib.request import Request

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mlide import updates


CONTENTS = bytes(range(33))
TAG = "v0.7.1"
CDN = "https://release-assets.githubusercontent.com/github-production-release-asset/a?signature=example"


def release_asset(portable=False):
    kind = "portable.zip" if portable else "setup.exe"
    name = f"ML-IDE-0.7.1-{kind}"
    return {
        "name": name, "url": f"https://github.com/{updates.REPO}/releases/download/{TAG}/{name}",
        "size": len(CONTENTS), "digest": "sha256:" + sha256(CONTENTS).hexdigest(),
    }


class Response(BytesIO):
    def __init__(self, content, url=CDN, status=200, headers=None):
        super().__init__(content)
        self.url = url
        self.status = status
        self.headers = headers or {}

    def geturl(self):
        return self.url


def raises(expected, call):
    try:
        call()
    except expected:
        return
    raise AssertionError(f"Expected {expected.__name__}")


def test_release_metadata_and_canonical_assets():
    installer, portable = release_asset(), release_asset(True)
    latest = {"tag": TAG, "assets": [portable, installer]}
    assert updates.select_asset(latest) == installer
    assert updates.select_asset(latest, portable=True) == portable
    for invalid in (
        {**installer, "url": installer["url"].replace(updates.REPO, "other/project")},
        {**installer, "url": installer["url"] + "?query=1"},
        {**installer, "url": installer["url"].replace(f"/{TAG}/", "/v0.7.0/")},
        {**installer, "digest": None}, {**installer, "digest": "sha1:" + "a" * 64},
        {**installer, "size": 0}, {**installer, "size": True}, {**installer, "name": "another.exe"},
    ):
        assert updates.select_asset({"tag": TAG, "assets": [invalid]}) is None, invalid
    assert updates.select_asset({"tag": "../" + TAG, "assets": [installer]}) is None

    metadata = {"tag_name": TAG, "name": "Test", "assets": [
        {"name": installer["name"], "browser_download_url": installer["url"], "size": installer["size"],
         "digest": installer["digest"].upper()},
        {"name": "legacy", "browser_download_url": ""},
    ]}
    fetched = updates.fetch_latest(opener=lambda req, timeout: Response(json.dumps(metadata).encode()))
    assert fetched["assets"] == [installer, {"name": "legacy", "url": "", "size": 0, "digest": None}]
    assert updates.check("0.7.0", lambda: fetched)["status"] == "new"


def test_stable_manifest_then_rest_fallback():
    installer = release_asset()
    raw_asset = {
        "name": installer["name"], "browser_download_url": installer["url"], "size": installer["size"],
        "digest": installer["digest"], "state": "uploaded",
    }
    valid = json.dumps({"tag_name": TAG, "assets": [raw_asset]}).encode()
    wrong_repo = valid.replace(updates.REPO.encode(), b"elsewhere/project")
    requested = []

    def open_primary(request, timeout):
        requested.append(request.full_url)
        assert request.get_header("Cache-control") == "no-cache"
        assert request.full_url == updates.MANIFEST
        return Response(valid)

    assert updates.select_asset(updates.fetch_latest(opener=open_primary)) == installer
    assert requested == [updates.MANIFEST]

    for payload in (None, b"broken json", wrong_repo):
        requested.clear()

        def open_fallback(request, timeout):
            requested.append(request.full_url)
            if request.full_url == updates.MANIFEST:
                if payload is None:
                    raise HTTPError(updates.MANIFEST, 404, "Old release", {}, None)
                return Response(payload)
            assert request.full_url == updates.API
            return Response(valid, url=updates.API)

        assert updates.select_asset(updates.fetch_latest(opener=open_fallback)) == installer
        assert requested == [updates.MANIFEST, updates.API]


def test_notes_cover_skipped_versions():
    latest = {"tag": "v0.9.2", "body": "Latest changes", "history": [
        {"tag": "v0.8.1", "body": "Older changes"},
        {"tag": "v0.10.0", "body": "Future"},
        {"tag": "v0.9.1", "body": "Recent changes"},
        {"tag": "v0.8.0", "body": "Already installed"},
        {"tag": "release", "body": "Malformed tag"},
    ]}
    result = updates.check("0.8.0", lambda: latest)
    assert result["status"] == "new"
    assert result["latest"]["body"] == ("## v0.9.2\n\nLatest changes\n\n## v0.9.1\n\nRecent changes\n\n"
                                        "## v0.8.1\n\nOlder changes")
    assert latest["body"] == "Latest changes"
    assert updates.check("0.9.1", lambda: latest)["latest"]["body"] == "Latest changes"
    assert updates.check("0.8.0", lambda: {"tag": 812})["status"] == "error"


def test_download_verifies_before_replacing():
    asset = release_asset()
    latest = {"tag": TAG, "assets": [asset]}
    progress = []

    class IncrementalResponse(Response):
        def read(self, size=-1):
            raise AssertionError("A blocking full-buffer read was used")

    def open_release(request, timeout):
        assert request.full_url == asset["url"] and request.get_method() == "GET"
        assert request.get_header("Accept-encoding") == "identity" and timeout == 7
        return IncrementalResponse(CONTENTS, headers={"Content-Length": str(len(CONTENTS))})

    with tempfile.TemporaryDirectory() as root:
        destination = Path(root) / "обновление.exe"
        destination.write_bytes(b"old")
        with patch.object(updates, "_CHUNK_BYTES", 8):
            output = updates.download_update(latest, asset, destination, timeout=7, opener=open_release,
                                             progress=lambda received, total: progress.append((received, total)))
        assert output == destination and destination.read_bytes() == CONTENTS
        assert updates.verify_update(latest, asset, output)
        assert progress == [(i, len(CONTENTS)) for i in (0, 8, 16, 24, 32, 33)]
        assert list(destination.parent.iterdir()) == [destination]
        destination.write_bytes(b"\xff" + CONTENTS[1:])
        assert not updates.verify_update(latest, asset, output)


def test_bad_streams_and_cancellation_keep_existing_file():
    asset = release_asset()
    latest = {"tag": TAG, "assets": [asset]}
    with tempfile.TemporaryDirectory() as root:
        destination = Path(root) / asset["name"]
        destination.write_bytes(b"old")

        def verify_failure(response, error=ValueError):
            raises(error, lambda: updates.download_update(latest, asset, destination,
                                                         opener=lambda req, timeout: response))
            assert destination.read_bytes() == b"old"
            assert list(destination.parent.iterdir()) == [destination]

        verify_failure(Response(CONTENTS[:-1]))
        verify_failure(Response(CONTENTS + b"\x00"))
        verify_failure(Response(b"\xff" + CONTENTS[1:]))
        verify_failure(Response(CONTENTS, headers={"Content-Length": "01"}))
        verify_failure(Response(CONTENTS, status=206))
        verify_failure(Response(CONTENTS, url="https://github.com.attack.invalid/file"), URLError)

        received = []
        raises(updates.DownloadCancelled, lambda: updates.download_update(
            latest, asset, destination, opener=lambda req, timeout: Response(CONTENTS),
            progress=lambda written, total: received.append(written), cancel=lambda: len(received) >= 2,
        ))
        assert received == [0, len(CONTENTS)]
        assert destination.read_bytes() == b"old" and list(destination.parent.iterdir()) == [destination]

        def never_open(*args, **kwargs):
            raise AssertionError("The network should not be opened")

        raises(ValueError, lambda: updates.download_update({"tag": TAG}, asset, destination, opener=never_open))
        raises(updates.DownloadCancelled, lambda: updates.download_update(latest, asset, destination, cancel=lambda: True,
                                                                         opener=never_open))


def test_redirect_policy():
    request = Request(release_asset()["url"])
    handler = updates._GitHubRedirect()
    assert handler.redirect_request(request, None, 302, "", {}, CDN).full_url == CDN
    for url in (
        "http://release-assets.githubusercontent.com/file",
        "https://release-assets.githubusercontent.com.example.org/file",
        "https://example.org/file",
        "https://user@release-assets.githubusercontent.com/file",
        "https://release-assets.githubusercontent.com:8443/file",
    ):
        raises(URLError, lambda: handler.redirect_request(request, None, 302, "", {}, url))


if __name__ == "__main__":
    test_release_metadata_and_canonical_assets()
    test_stable_manifest_then_rest_fallback()
    test_notes_cover_skipped_versions()
    test_download_verifies_before_replacing()
    test_bad_streams_and_cancellation_keep_existing_file()
    test_redirect_policy()
    print("UPDATE DOWNLOAD OK")
