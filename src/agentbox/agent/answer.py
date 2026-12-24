"""Parse closed-form answers. Format validation cannot establish numerical correctness."""

import re

MARKER = re.compile(r"@([^\[\]\s@]+)\[")


def parse_answers(text: str) -> dict[str, str]:
    """Read @field[value] records including nested arrays. Reject ambiguity, not just bad syntax."""
    pos = 0
    result: dict[str, str] = {}
    while pos < len(text):
        match = MARKER.search(text, pos)
        end = match.start() if match else len(text)
        if text[pos:end].strip(" \t\r\n,;，；"):
            raise ValueError("Unexpected text outside @field[value]")
        if match is None:
            break
        name = match[1]
        if name in result:
            raise ValueError("Duplicate answer field")
        depth = 1
        start = pos = match.end()
        while pos < len(text) and depth:
            depth += int(text[pos] == "[") - int(text[pos] == "]")
            pos += 1
        value = text[start : pos - 1].strip()
        if depth or not value:
            raise ValueError("Empty or unterminated answer")
        result[name] = value
    if not result:
        raise ValueError("Expected @field[value]")
    return result


def validated_answer(text: str, requested_format: str) -> dict[str, str]:
    if not text.strip():
        raise ValueError("Empty response")
    if not requested_format.strip():
        return {}
    answers = parse_answers(text)
    required = set(MARKER.findall(requested_format))
    if required and required != set(answers):
        raise ValueError("Returned fields differ from the requested fields")
    return answers
