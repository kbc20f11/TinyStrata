"""Apply the tracked Qwen4 source patch without requiring Git in the installer."""

from pathlib import Path
import re
import sys


HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def apply_patch(source: Path, patch: Path) -> None:
    # Match every context and removed line exactly so upstream divergence fails.
    sections = re.split(r"(?m)^diff --git ", patch.read_text(encoding="utf-8"))
    if sections[0].strip() or len(sections) < 2:
        raise ValueError("expected a Git unified diff")
    outputs = {}
    for section in sections[1:]:
        filename, marker, body = section.partition("\n--- ")
        if not marker:
            raise ValueError(f"missing patched file: {filename}")
        old, new, hunks = body.split("\n", 2)
        if not new.startswith("+++ b/"):
            raise ValueError(f"invalid patch destination: {new}")
        name = new.removeprefix("+++ b/")
        relative = Path(name)
        creating = old == "/dev/null"
        if (not creating and old != f"a/{name}") or relative.drive or relative.root or ".." in relative.parts:
            raise ValueError(f"invalid patch path: {name}")
        path = source / relative
        if creating and path.exists():
            raise ValueError(f"new patch file already exists: {name}")
        original = [] if creating else path.read_text(encoding="utf-8").splitlines(keepends=True)
        result = []
        previous = 0
        chunks = re.split(r"(?m)(?=^@@ )", hunks)
        if chunks[0] or len(chunks) < 2:
            raise ValueError(f"no hunks for {name}")
        for chunk in chunks[1:]:
            header, _, lines = chunk.partition("\n")
            match = HUNK.match(header)
            if match is None:
                raise ValueError(f"invalid patch hunk: {header}")
            length = int(match[2] or 1)
            before = int(match[1]) - (length > 0)
            if before < previous:
                raise ValueError(f"overlapping hunks for {name}")
            unchanged, inserted = [], []
            for line in lines.splitlines(keepends=True):
                if line == "\n":
                    if len(unchanged) == length and len(inserted) == int(match[4] or 1):
                        continue
                    # A stored diff can spell an empty context line without its space.
                    line = " " + line
                if not line or line[0] not in " +-":
                    raise ValueError(f"invalid patch row for {name}: {line!r}")
                if line[0] != "+":
                    unchanged.append(line[1:])
                if line[0] != "-":
                    inserted.append(line[1:])
            if (len(unchanged) != length or len(inserted) != int(match[4] or 1)
                    or original[before:before + length] != unchanged):
                raise ValueError(f"patch does not match {name} at line {before + 1}")
            result.extend(original[previous:before])
            result.extend(inserted)
            previous = before + length
        result.extend(original[previous:])
        outputs[path] = "".join(result)

    for path, contents in outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    apply_patch(*(Path(argument) for argument in sys.argv[1:]))
