"""Create a separate Git checkout only on an explicit Work session action."""

import os
import subprocess
import uuid
from pathlib import Path


def isolated_checkout(root):
    root = Path(root).resolve(strict=True)
    if not (root / ".git").exists() or root == root.parent:
        raise ValueError("Choose a local Git repository root first.")
    # Do not inherit overrides pointing at another checkout or index.
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("GIT_")}
    env.update(GIT_TERMINAL_PROMPT="0", GIT_OPTIONAL_LOCKS="0")

    def git(*args):
        try:
            result = subprocess.run(
                [
                    "git",
                    "-c",
                    "core.hooksPath=NUL",
                    "-c",
                    "core.fsmonitor=false",
                    "-C",
                    str(root),
                    *args,
                ],
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=60,
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ValueError(
                "Git unavailable or timed out. Check git worktree list."
            ) from exc
        if result.returncode:
            raise ValueError(
                result.stderr.decode("utf8", "replace")[:320] or "Git failed"
            )
        return result.stdout.decode("utf8", "replace").strip()

    if Path(git("rev-parse", "--show-toplevel")).resolve() != root:
        raise ValueError("Choose a Git repository root.")
    commit = git("rev-parse", "--verify", "HEAD^{commit}")
    if git("status", "--porcelain=v1", "--untracked-files=normal"):
        raise ValueError(
            "Commit or set aside pending changes before isolating a clean checkout."
        )
    suffix = uuid.uuid4().hex[:12]
    target = root.with_name(root.name + "-warp-" + suffix)
    branch = "warp/review-" + suffix
    if target.exists() or target.is_symlink():
        raise ValueError("Worktree destination already exists.")
    git("worktree", "add", "-b", branch, str(target), commit)
    return target, branch, commit
