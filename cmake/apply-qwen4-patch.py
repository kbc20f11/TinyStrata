"""Apply the tracked Qwen4 source patch without requiring Git in the installer."""

from pathlib import Path
import re
import sys


HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def apply_patch(source: Path, patch: Path) -> None:
    # The tracked patch modifies existing UTF-8 files only. Match every context
    # and removed line exactly so upstream divergence fails during the build.
    sections = re.split(r"(?m)^diff --git ", patch.read_text(encoding="utf-8"))
    if sections[0].strip() or len(sections) < 2:
        raise ValueError("expected a Git unified diff")
    outputs = {}
    for section in sections[1:]:
        filename, marker, body = section.partition("\n--- a/")
        if not marker:
            raise ValueError(f"expected an existing patched file: {filename}")
        old_name, new, hunks = body.split("\n", 2)
        relative = Path(old_name)
        if new != f"+++ b/{old_name}" or relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"invalid patch path: {old_name}")
        path = source / relative
        original = path.read_text(encoding="utf-8").splitlines(keepends=True)
        result = []
        previous = 0
        chunks = re.split(r"(?m)(?=^@@ )", hunks)
        if chunks[0] or len(chunks) < 2:
            raise ValueError(f"no hunks for {old_name}")
        for chunk in chunks[1:]:
            header, _, lines = chunk.partition("\n")
            match = HUNK.match(header)
            if match is None:
                raise ValueError(f"invalid patch hunk: {header}")
            before, length = int(match[1]) - 1, int(match[2] or 1)
            if before < previous:
                raise ValueError(f"overlapping hunks for {old_name}")
            unchanged, inserted = [], []
            for line in lines.splitlines(keepends=True):
                if line == "\n":
                    if len(unchanged) == length and len(inserted) == int(match[4] or 1):
                        continue
                    # A stored diff can spell an empty context line without its space.
                    line = " " + line
                if not line or line[0] not in " +-":
                    raise ValueError(f"invalid patch row for {old_name}: {line!r}")
                if line[0] != "+":
                    unchanged.append(line[1:])
                if line[0] != "-":
                    inserted.append(line[1:])
            if (len(unchanged) != length or len(inserted) != int(match[4] or 1)
                    or original[before:before + length] != unchanged):
                raise ValueError(f"patch does not match {old_name} at line {before + 1}")
            result.extend(original[previous:before])
            result.extend(inserted)
            previous = before + length
        result.extend(original[previous:])
        outputs[path] = "".join(result)

    for path, contents in outputs.items():
        path.write_text(contents, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    apply_patch(*(Path(argument) for argument in sys.argv[1:]))
