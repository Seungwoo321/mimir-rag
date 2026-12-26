import argparse
import ast
import io
import os
import subprocess
import sys
import tarfile
import tempfile
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def comments(path: Path):
    data = path.read_bytes()
    for token in tokenize.tokenize(io.BytesIO(data).readline):
        if token.type == tokenize.COMMENT:
            yield token.start[0]
    for node in ast.walk(ast.parse(data)):
        if isinstance(node, ast.Expr) and isinstance(node.value, (ast.Constant, ast.JoinedStr)):
            if isinstance(node.value, ast.JoinedStr) or isinstance(node.value.value, (str, bytes)):
                yield node.lineno


def lint():
    paths = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"]
    )
    violations = [
        f"{path}:{line}: express intent in code or design"
        for name in paths.split(b"\0")
        if (path := Path(os.fsdecode(name))).suffix in {".py", ".pyi", ".pyw"} and path.is_file()
        for line in comments(path)
    ]
    if violations:
        sys.exit("\n".join(violations))


def validate_hosts(dist, env):
    with tarfile.open(next(dist.glob("*.tar.gz"))) as archive:
        archive.extractall(dist, filter="data")
    (package,) = (entry for entry in dist.iterdir() if entry.is_dir())
    env.update(CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1", DISABLE_AUTOUPDATER="1")
    for target in (
        ".claude-plugin/marketplace.json",
        ".claude-plugin/plugin.json",
        "commands",
        "skills",
    ):
        subprocess.run(
            ["claude", "plugin", "validate", target, "--strict"], cwd=package, env=env, check=True
        )


def check():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--hosts", action="store_true")
    mode.add_argument("--tests", nargs="+")
    options = parser.parse_args()
    os.chdir(ROOT)
    if not options.tests:
        lint()
    scratch = ROOT / ".local/tmp"
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch.resolve()) as directory:
        env = {
            "PATH": os.environ["PATH"],
            "HOME": directory,
            "TMPDIR": directory,
            "MYPY_CACHE_DIR": directory + "/mypy",
            "RUFF_NO_CACHE": "true",
            "PYTHONDONTWRITEBYTECODE": "1",
            "HF_HUB_OFFLINE": "1",
            "UV_OFFLINE": "1",
            "PIP_NO_INDEX": "1",
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        }

        def run(*args):
            subprocess.run([sys.executable, *args], check=True, env=env)

        pytest = ["-m", "pytest", "-p", "pytest_asyncio.plugin", "-p", "no:cacheprovider", "-q"]
        if options.tests:
            run(*pytest, *options.tests)
            return
        dist = Path(directory) / "dist"
        run("-m", "ruff", "check", ".")
        run("-m", "ruff", "format", "--check", ".")
        run("-m", "mypy", "src")
        run("scripts/validate_package.py")
        run(*pytest)
        run("-m", "build", "--no-isolation", "--outdir", str(dist))
        if options.hosts:
            validate_hosts(dist, env)


if __name__ == "__main__":
    check()
