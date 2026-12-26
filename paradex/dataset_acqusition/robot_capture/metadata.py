"""Freeze the invocation once. Reserve and document each episode before triggering."""

from datetime import datetime
import json
from pathlib import Path
import shlex
import subprocess
import sys

import yaml

from .input_control import uses_middle_pedal


def git_state():
    root = Path(__file__).resolve().parents[3]

    def git(*args):
        return subprocess.check_output(
            ["git", "--no-optional-locks", "-C", str(root), *args],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=3,
        ).strip()

    try:
        return dict(
            commit=git("rev-parse", "HEAD"),
            branch=git("branch", "--show-current"),
            dirty=bool(git("status", "--porcelain")),
        )
    except (OSError, subprocess.SubprocessError):
        return dict(commit=None, branch=None, dirty=None)


class CaptureRecord:
    def __init__(self, args, hands, options, argv):
        command = [sys.executable, sys.argv[0], *argv]
        self.invocation = dict(
            argv=command, command=shlex.join(command), cwd=str(Path.cwd()), git=git_state()
        )
        self.settings = dict(
            arguments=vars(args).copy(),
            hands=hands.copy(),
            middle_pedal=uses_middle_pedal(args),
            session={key: str(v) if isinstance(v, Path) else v for key, v in options.items()},
        )

    def save(self, directory, name, index):
        directory = Path(directory)
        settings = dict(self.settings, arguments=dict(self.settings["arguments"], name=name))
        metadata = dict(
            self.invocation,
            name=name,
            episode=index,
            capture_requested_at=datetime.now().astimezone().isoformat(),
        )
        config_text = yaml.safe_dump(settings, sort_keys=False, allow_unicode=True)
        metadata_text = json.dumps(metadata, ensure_ascii=False, indent=2) + "\n"
        # Fail before opening writers on an existing episode or on NAS errors.
        directory.mkdir(parents=True, exist_ok=False)
        for filename, text in (
            ("capture_config.yaml", config_text),
            ("capture_metadata.json", metadata_text),
        ):
            with (directory / filename).open("x", encoding="utf-8") as out:
                out.write(text)
