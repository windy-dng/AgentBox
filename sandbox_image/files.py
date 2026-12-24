"""File broker inside the sandbox. Never resolve user symlinks, even at intermediate levels."""

import json
import os
import stat
import sys
from contextlib import ExitStack
from pathlib import PurePosixPath


def handle(op: str, path: str, stage: str, limit: int) -> dict:
    if path.startswith("/") or "\\" in path or ".." in path.split("/") or "/" in stage:
        raise ValueError("invalid path")
    parts = PurePosixPath(path).parts
    flags = os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY
    with ExitStack() as stack:
        root = os.open("/workspace", flags)
        stack.callback(os.close, root)
        fd = root
        for p in parts if op == "list" else parts[:-1]:
            if op == "put":
                try:
                    os.mkdir(p, dir_fd=fd)
                except FileExistsError:
                    pass
            fd = os.open(p, flags, dir_fd=fd)
            stack.callback(os.close, fd)
        if op == "list":
            items = []
            for name in os.listdir(fd):
                if name.startswith("."):
                    continue
                s = os.stat(name, dir_fd=fd, follow_symlinks=False)
                if stat.S_ISREG(s.st_mode) or stat.S_ISDIR(s.st_mode):
                    items.append(
                        {"name": name, "size": s.st_size, "is_dir": stat.S_ISDIR(s.st_mode)}
                    )
                if len(items) > 1000:
                    raise ValueError("too many files")
            return {"files": items}
        if op == "clear":
            try:
                os.unlink(stage, dir_fd=root)
            except FileNotFoundError:
                pass
            return {}
        leaf = parts[-1]
        if op == "put":
            try:
                current = os.stat(leaf, dir_fd=fd, follow_symlinks=False)
                if not stat.S_ISREG(current.st_mode):
                    raise ValueError("irregular leaf")
            except FileNotFoundError:
                pass
            os.replace(stage, leaf, src_dir_fd=root, dst_dir_fd=fd)
            return {}
        if op != "get":
            raise ValueError("invalid op")
        src = os.open(leaf, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=fd)
        stack.callback(os.close, src)
        info = os.fstat(src)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("irregular file")
        if info.st_size > limit:
            return {"error": "too_large"}
        # Stage a standalone regular file, so Docker never receives a user path.
        dst = os.open(stage, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600, dir_fd=root)
        with os.fdopen(dst, "wb") as out:
            n = 0
            while block := os.read(src, 65536):
                n += len(block)
                if n > limit:
                    return {"error": "too_large"}
                out.write(block)
        return {"size": n}


if __name__ == "__main__":
    try:
        result = handle(*sys.argv[1:4], int(sys.argv[4]))
    except FileNotFoundError:
        result = {"error": "not_found"}
    except (OSError, ValueError):
        result = {"error": "invalid_path"}
    print(json.dumps(result))
