"""Prompts as files: load a prompt by name and version, then fill in its fields.

A prompt lives in `prompts/<name>/<version>.md`. The file is the prompt text. A field is
written `{{field}}`, so single braces (JSON, for example) need no escaping. A file may start
with a short header between two `---` lines:

    ---
    change: say which labels are allowed
    ---
    You are DeskMate, ...

    prompt = load_prompt("triage", "v2")
    system = prompt.render()                      # raises if a field has no value

Run it: `uv run python -m deskmate.prompts [NAME [VERSION]]`
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROMPTS_DIR = Path(__file__).resolve().parents[2] / "prompts"

_FIELD = re.compile(r"\{\{\s*(\w+)\s*\}\}")
_NUMBERED = re.compile(r"v(\d+)")


class PromptError(ValueError):
    """A prompt file is missing, or a prompt was rendered with the wrong fields."""


@dataclass(frozen=True)
class Prompt:
    name: str
    version: str
    text: str  # the template, header removed
    meta: dict[str, Any] = field(default_factory=dict)  # the header, if the file has one
    path: Path | None = None

    @property
    def label(self) -> str:
        return f"{self.name}/{self.version}"

    @property
    def fields(self) -> list[str]:
        """The field names the template uses, in order of first use."""
        seen: list[str] = []
        for name in _FIELD.findall(self.text):
            if name not in seen:
                seen.append(name)
        return seen

    def render(self, **values: str) -> str:
        """The prompt with every `{{field}}` filled in.

        A field with no value raises, and so does a value with no field: a prompt that is
        sent with a hole in it, or without the data you meant to give it, fails silently.
        """
        missing = [name for name in self.fields if name not in values]
        if missing:
            raise PromptError(f"prompt {self.label} needs a value for: {', '.join(missing)}")
        unknown = [name for name in values if name not in self.fields]
        if unknown:
            raise PromptError(f"prompt {self.label} has no field named: {', '.join(unknown)}")
        # One pass over the template, so braces inside a value are never read as fields.
        return _FIELD.sub(lambda match: str(values[match.group(1)]), self.text)


def versions(name: str, directory: Path = PROMPTS_DIR) -> list[str]:
    """The versions of a prompt: numbered ones (v1, v2, ...) in order, then the named ones."""
    found = [path.stem for path in (directory / name).glob("*.md")]
    numbered = sorted((v for v in found if _NUMBERED.fullmatch(v)), key=lambda v: int(v[1:]))
    return numbered + sorted(v for v in found if not _NUMBERED.fullmatch(v))


def names(directory: Path = PROMPTS_DIR) -> list[str]:
    return sorted(
        path.name
        for path in directory.iterdir()
        if path.is_dir() and versions(path.name, directory)
    )


def load_prompt(name: str, version: str | None = None, *, directory: Path = PROMPTS_DIR) -> Prompt:
    """Load `prompts/<name>/<version>.md`. With no version, the highest numbered one (vN)."""
    available = versions(name, directory)
    if not available:
        raise PromptError(f"no prompt named {name!r} in {directory}")
    if version is None:
        numbered = [v for v in available if _NUMBERED.fullmatch(v)]
        if not numbered:
            raise PromptError(
                f"prompt {name!r} has no numbered version; name one of: {', '.join(available)}"
            )
        version = numbered[-1]
    if version not in available:
        raise PromptError(
            f"prompt {name!r} has no version {version!r}; it has: {', '.join(available)}"
        )
    path = directory / name / f"{version}.md"
    try:
        meta, text = _split_header(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as err:
        raise PromptError(
            f"{path}: the header is not valid YAML ({type(err).__name__}). "
            "A value that contains a colon must be in double quotes, "
            'for example  change: "my fix: shorter answers"'
        ) from err
    return Prompt(name=name, version=version, text=text, meta=meta, path=path)


def _split_header(raw: str) -> tuple[dict[str, Any], str]:
    if raw.startswith("---\n"):
        header, separator, body = raw[4:].partition("\n---\n")
        if separator:
            meta = yaml.safe_load(header) or {}
            if not isinstance(meta, dict):
                raise PromptError("a prompt header must be `key: value` lines")
            return meta, body.strip()
    return {}, raw.strip()


def main() -> None:
    args = sys.argv[1:]
    if not args:
        for name in names():
            print(f"{name:<18} {', '.join(versions(name))}")
        return
    try:
        prompt = load_prompt(args[0], args[1] if len(args) > 1 else None)
    except PromptError as error:
        sys.exit(str(error))
    print(f"# {prompt.label}   fields: {', '.join(prompt.fields) or 'none'}")
    for key, value in prompt.meta.items():
        print(f"# {key}: {value}")
    print()
    print(prompt.text)


if __name__ == "__main__":
    main()
