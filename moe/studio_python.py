"""Isolated helper for approved Python dependency setup and notebook runs."""

import os
import subprocess
import sys
import venv
from pathlib import Path


def install(target, name):
    home = Path(target)
    if (
        home.resolve() != home
        or home.name != "venv"
        or home.parent != Path.cwd().parent
        and not Path.cwd().is_relative_to(home.parent / "project")
    ):
        raise ValueError("Invalid setup location.")
    venv.EnvBuilder(with_pip=True, system_site_packages=False).create(home)
    python = home / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    subprocess.run(
        [
            str(python),
            "-I",
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "--no-input",
            "-r",
            name,
        ],
        check=True,
    )


def execute(name):
    import nbformat
    from nbclient import NotebookClient

    path = Path(name)
    book = nbformat.read(path, as_version=4)
    if len(book.cells) > 100:
        raise ValueError("Choose a notebook with at most 100 cells.")
    # Never take a kernelspec command from the supplied document.
    book.metadata["kernelspec"] = {"name": "python3", "language": "python", "display_name": "Python 3"}
    runner = NotebookClient(
        book,
        kernel_name="python3",
        timeout=60,
        allow_errors=False,
        resources={"metadata": {"path": str(path.resolve().parent)}},
    )
    try:
        runner.execute()
    finally:
        raw = nbformat.writes(book).encode("utf-8")
        if len(raw) <= 4 * 1024 * 1024:
            path.write_bytes(raw)
            for n, cell in enumerate(book.cells):
                for out in cell.get("outputs", []):
                    value = (
                        out.get("text") or out.get("data", {}).get("text/plain") or out.get("evalue")
                    )
                    if value:
                        print("Cell", n + 1, str(value)[:2400])
        else:
            print("Notebook outputs exceeded 4 MiB. Reduce their size and rerun.")


if __name__ == "__main__":
    if sys.argv[1] == "install":
        install(*sys.argv[2:])
    elif sys.argv[1] == "notebook":
        execute(sys.argv[2])
    else:
        raise ValueError("Unknown Python action.")
