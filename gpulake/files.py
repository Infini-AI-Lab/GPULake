"""Files a job without a workspace takes with it (`files`) and brings back (`outputs`).

A caller with no sandbox (a host token: e.g. a studio app on a Mac) or one that asks for no workspace copy
(`workspace: false`) runs a job on a remote machine in the lease's image. Small inputs travel as an uploaded tar
(POST /v1/files, streamed to disk, at most `runner.files_max_mb`): it is unpacked into the job's working directory on
the machine before the job starts, by the same transport that copies a sandbox's workspace. `outputs` are paths
relative to that directory; when the job exits they are packed into one tar on the coordinator
(GET /v1/jobs/J/outputs; `gpurun outputs J`), at most `runner.outputs_max_mb`, and kept `runner.outputs_keep`.
"""
from __future__ import annotations

import os
import posixpath
import secrets
import tarfile

MAX_OUTPUTS = 32


class FilesError(Exception):
    def __init__(self, status: int, msg: str):
        super().__init__(msg)
        self.status, self.msg = status, msg


def new_id() -> str:
    return "F" + secrets.token_hex(8)


def safe_rel(path: str) -> bool:
    """A relative path that stays inside the directory it is relative to."""
    if not path or path.startswith("/") or "\0" in path or "\n" in path or "\\" in path:
        return False
    norm = posixpath.normpath(path)
    return norm not in (".", "..") and not norm.startswith("../")


def check_outputs(v) -> list[str]:
    """`outputs`: up to MAX_OUTPUTS paths (files or directories) relative to the job's working directory."""
    if v is None or v == []:
        return []
    if isinstance(v, str):
        v = [v]
    if not isinstance(v, list) or len(v) > MAX_OUTPUTS or not all(isinstance(x, str) for x in v):
        raise FilesError(400, f"outputs must be a list of up to {MAX_OUTPUTS} paths")
    bad = [x for x in v if not safe_rel(x)]
    if bad:
        raise FilesError(400, f"outputs must be paths relative to the job's working directory, without '..': "
                              f"{', '.join(map(repr, bad[:4]))}")
    out = []
    for x in v:
        n = posixpath.normpath(x)
        if n not in out:
            out.append(n)
    return out


def check_tar(path: str) -> tuple[int, int]:
    """(entries, bytes of file data) of an uploaded tar. Only plain files and directories at relative paths inside
    the archive: no links, devices or names that climb out with '..' (they would be unpacked on the machine)."""
    n = size = 0
    try:
        with tarfile.open(path, mode="r:") as tf:
            for m in tf:
                name = m.name[2:] if m.name.startswith("./") else m.name
                if name in ("", "."):
                    continue
                if not safe_rel(name):
                    raise FilesError(400, f"files: {m.name!r} is not a relative path inside the archive")
                if not (m.isfile() or m.isdir()):
                    raise FilesError(400, f"files: {m.name!r} is not a plain file or directory (links, devices "
                                          f"are not accepted)")
                n += 1
                size += m.size if m.isfile() else 0
    except tarfile.TarError as e:
        raise FilesError(400, f"files: not an uncompressed tar archive ({e})") from None
    if n == 0:
        raise FilesError(400, "files: the archive is empty")
    return n, size


async def receive(content, dest: str, max_bytes: int) -> int:
    """Stream a request body (aiohttp StreamReader) into dest (mode 0600); FilesError 413 past max_bytes."""
    got = 0
    fd = os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "wb") as f:
            while True:
                chunk = await content.read(1 << 20)
                if not chunk:
                    break
                got += len(chunk)
                if got > max_bytes:
                    raise FilesError(413, f"files: over the {max_bytes / 2**20:.0f} MiB a job's files may have; "
                                          f"keep large inputs (models, datasets) in the image or on the server")
                f.write(chunk)
    except BaseException:
        try:
            os.unlink(dest)
        except OSError:
            pass
        raise
    return got
