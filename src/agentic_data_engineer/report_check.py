"""Light structural check of the agent's ``report.md``.

The host cannot judge whether the report's reasoning is right, but it can
catch a missing, empty or skeletal report. A report passes when it has at least
``MIN_WORDS`` words and, for every required topic, a Markdown heading (any
level from ``#`` to ``######``) whose text contains one of the topic's keywords,
followed by some text before the next heading of the same or a higher level.
"""

import re
from pathlib import Path

MIN_WORDS = 300

# Topic -> keywords; a heading matches when it contains any keyword (case-insensitive).
REQUIRED_TOPICS: dict[str, tuple[str, ...]] = {
    "Modality and skill": ("modality",),
    "Target candidates": ("target",),
    "Split strategy": ("split",),
    "Validation results": ("validation",),
    "Limitations and assumptions": ("limitation", "assumption"),
}
AUGMENTATION_TOPIC = ("Augmentation", ("augmentation",))

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


def check_report(path: Path, *, augmentation: bool = False) -> list[str]:
    """Return problems with ``report.md``; an empty list means it passes."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return [f"{path.name} is missing; write it as described in the system prompt (section 9)."]
    except (OSError, UnicodeDecodeError) as exc:
        return [f"{path.name} cannot be read: {exc}"]

    problems = []
    words = len(text.split())
    if words < MIN_WORDS:
        problems.append(
            f"{path.name} has only {words} words; it must document the decisions "
            f"listed in the system prompt, section 9 (at least {MIN_WORDS} words)."
        )

    sections = _sections(text)
    topics = dict(REQUIRED_TOPICS)
    if augmentation:
        topics[AUGMENTATION_TOPIC[0]] = AUGMENTATION_TOPIC[1]
    missing, empty = [], []
    for topic, keywords in topics.items():
        matches = [body for title, body in sections if any(k in title.lower() for k in keywords)]
        if not matches:
            missing.append(topic)
        elif not any(body.strip() for body in matches):
            empty.append(topic)
    if missing:
        problems.append(
            f"{path.name} has no section for: {', '.join(missing)} "
            "(use a Markdown heading that names the topic)."
        )
    if empty:
        problems.append(f"{path.name} has empty sections for: {', '.join(empty)}.")
    return problems


def _sections(text: str) -> list[tuple[str, str]]:
    """(heading text, body) pairs; a body runs until the next heading of the same or a higher level.

    Lines inside fenced code blocks are never headings.
    """
    headings: list[tuple[int, int, str]] = []  # (line index, level, title)
    lines = text.splitlines()
    fenced = False
    for index, line in enumerate(lines):
        if line.lstrip().startswith(("```", "~~~")):
            fenced = not fenced
            continue
        match = None if fenced else _HEADING.match(line)
        if match:
            headings.append((index, len(match.group(1)), match.group(2)))
    sections = []
    for position, (index, level, title) in enumerate(headings):
        end = len(lines)
        for next_index, next_level, _ in headings[position + 1:]:
            if next_level <= level:
                end = next_index
                break
        body = "\n".join(
            line for line in lines[index + 1:end] if not _HEADING.match(line)
        )
        sections.append((title, body))
    return sections
