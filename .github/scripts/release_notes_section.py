"""Print one release's section of RELEASE_NOTES.md, for the GitHub Release body.

Usage: python .github/scripts/release_notes_section.py v3.16.0 [RELEASE_NOTES.md]

The section is the text under the heading ``## 3.16.0`` (optionally followed by
`` — <date>``) up to the next ``## `` heading, without the heading itself. If the
file has no section for that version, a one-line pointer to the file is printed
instead, so a release is never blocked on its notes.
"""

import re
import sys
from pathlib import Path


def section(text: str, version: str) -> str | None:
    heading = re.compile(rf"^## {re.escape(version)}(\s|$)")
    lines = text.splitlines()
    for start, line in enumerate(lines):
        if heading.match(line):
            body = []
            for line in lines[start + 1 :]:
                if line.startswith("## "):
                    break
                body.append(line)
            return "\n".join(body).strip() or None
    return None


def main() -> int:
    if len(sys.argv) not in (2, 3):
        print(__doc__, file=sys.stderr)
        return 2
    version = sys.argv[1].removeprefix("refs/tags/").removeprefix("v")
    path = Path(sys.argv[2] if len(sys.argv) == 3 else "RELEASE_NOTES.md")
    found = section(path.read_text(encoding="utf-8"), version)
    if found is None:
        found = f"See RELEASE_NOTES.md for the notes of {version}."
    print(found)
    return 0


if __name__ == "__main__":
    sys.exit(main())
