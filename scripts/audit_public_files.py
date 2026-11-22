"""Scan tracked and proposed public files; never read ignored local runs."""
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def main():
    names = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=ROOT).decode().split("\0")
    paths = sorted({Path(name) for name in names if name})
    private = re.compile(r"/(?:Users|home)/[A-Za-z][A-Za-z0-9_.-]+/")
    secrets = re.compile(r"(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{50,}|"
                         r"-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----)")
    errors = []
    for relative in paths:
        path = ROOT / relative
        if not path.is_file():
            continue
        if any(part in {".env", "__pycache__", ".pytest_cache", "runs", "tmp", "build"}
               for part in relative.parts):
            errors.append([str(relative), "private/cache path"])
        if path.stat().st_size >= 100_000_000:
            errors.append([str(relative), "oversized Git object"])
        if path.suffix.lower() in {".py", ".r", ".md", ".txt", ".json", ".csv",
                                   ".yml", ".yaml", ".toml", ".tex", ".cff"}:
            text = path.read_text(errors="replace")
            if private.search(text):
                errors.append([str(relative), "personal absolute path"])
            if secrets.search(text):
                errors.append([str(relative), "credential-shaped content"])
    print(json.dumps({"files_scanned": len(paths), "issues": errors}, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
