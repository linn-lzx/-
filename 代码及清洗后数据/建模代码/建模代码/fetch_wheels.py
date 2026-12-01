"""抓取 wheel 并解压到 project/pylibs（绕过 pip 的临时目录限制）。

支持断点续传与：优先官方 PyPI，失败后回退清华镜像。
"""
import json
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

BASE = Path(__file__).resolve().parent
PROJ = BASE.parent
WHEELS = PROJ / "wheels"
LIBS = PROJ / "pylibs"
WHEELS.mkdir(parents=True, exist_ok=True)
LIBS.mkdir(parents=True, exist_ok=True)

JSON_INDEXES = [
    "https://pypi.org/pypi/{pkg}/json",
    "https://pypi.tuna.tsinghua.edu.cn/pypi/{pkg}/json",
]
UA = {"User-Agent": "Mozilla/5.0"}


def candidates(pkg):
    out = []
    for tpl in JSON_INDEXES:
        try:
            req = urllib.request.Request(tpl.format(pkg=pkg), headers=UA)
            with urllib.request.urlopen(req, timeout=60) as r:
                meta = json.load(r)
        except Exception as exc:
            print("index failed", tpl, exc, flush=True)
            continue
        ver = meta["info"]["version"]
        for f in meta["releases"][ver]:
            n = f["filename"]
            if n.endswith(".whl") and "win_amd64" in n and (
                    "cp313" in n or "py3-none" in n):
                out.append((ver, f["url"], n))
    return out


def download(url, dst, tries=4):
    for i in range(tries):
        try:
            have = dst.stat().st_size if dst.exists() else 0
            req = urllib.request.Request(url, headers=UA)
            if have:
                req.add_header("Range", f"bytes={have}-")
            with urllib.request.urlopen(req, timeout=120) as r:
                mode = "ab" if have and r.status == 206 else "wb"
                if mode == "wb":
                    have = 0
                with open(dst, mode) as f:
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
            with zipfile.ZipFile(dst) as z:
                if z.testzip() is None:
                    return True
        except Exception as exc:
            print(f"  attempt {i + 1} failed: {exc}", flush=True)
            time.sleep(2)
    return False


def main():
    for pkg in sys.argv[1:] or ["xgboost", "lightgbm"]:
        ok = False
        for ver, url, name in candidates(pkg):
            dst = WHEELS / name
            if dst.exists():
                try:
                    with zipfile.ZipFile(dst) as z:
                        if z.testzip() is not None:
                            raise ValueError("corrupt")
                    ok = True
                    break
                except Exception:
                    dst.unlink(missing_ok=True)
            print("downloading", name, flush=True)
            if download(url, dst):
                ok = True
                break
        if not ok:
            print("FAILED", pkg, flush=True)
            continue
        with zipfile.ZipFile(WHEELS / name) as z:
            z.extractall(LIBS)
        print(f"installed {pkg} {ver} -> {LIBS}", flush=True)


if __name__ == "__main__":
    main()
