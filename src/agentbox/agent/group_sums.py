"""Independent, narrowly specified check for top-two group totals on a controlled CSV.

The request supplies column names, never executable expressions or expected values.
This trusted streaming check reads the original upload, not the model's DataFrame.
"""

import csv
import io
import re
from dataclasses import dataclass
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agentbox.errors import BoxError

from .answer import MARKER
from .execution_evidence import field_digest

MAX_BYTES = 4 * 1024 * 1024
MAX_GROUPS = 10_000
MAX_ROWS = 200_000
INTEGER = re.compile(r"[+-]?[0-9]{1,18}")


class GroupSumCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")
    group_by: str = Field(min_length=1, max_length=128, pattern=r"^[^\s@\[\]]+$")
    value: str = Field(min_length=1, max_length=128)

    @model_validator(mode="after")
    def distinct_columns(self) -> Self:
        if self.group_by in {"first", "second", "gap", self.value}:
            raise ValueError("Use distinct columns and a non-reserved group name")
        return self

    @property
    def answer_format(self) -> str:
        return (
            f"@{self.group_by}[第一名分组名称]\n@first[第一名总额，整数]\n"
            "@second[第二名总额，整数]\n@gap[差额，整数]"
        )

    def validate_contract(self, files: list[str], fmt: str) -> None:
        if len(files) != 1 or not files[0].lower().endswith(".csv"):
            raise ValueError("group_sum_check requires exactly one CSV")
        if sorted(MARKER.findall(fmt)) != sorted(MARKER.findall(self.answer_format)):
            raise ValueError("group_sum_check requires the group, first, second and gap fields")


@dataclass(frozen=True)
class GroupReference:
    digest: str
    rows: int
    groups: int
    parts: tuple[tuple[str, str], ...]

    def mismatch_hint(self, answers: dict[str, str]) -> str:
        """Report field roles and their definitions, never original cells or expected values."""
        wrong = [
            name if name in {"first", "second", "gap"} else "第一名分组名称"
            for name, expected in self.parts
            if name not in answers or field_digest({name: answers[name]}) != expected
        ]
        if not wrong:
            return ""
        details = "未通过的字段为 " + "、".join(wrong) + "。"
        if wrong == ["gap"]:
            return details + "请用两组总额直接相减，gap = first - second，重新打印全部字段。"
        return details + "按合计降序取第一名和第二名。差额为 gap = first - second。"


def _invalid() -> BoxError:
    return BoxError(
        "INVALID_GROUP_INPUT",
        "Expected one bounded UTF-8 CSV with unique headers, nonempty groups, integer values "
        "and at least two groups with a unique winner",
        422,
    )


def reference(
    check: GroupSumCheck, content: bytes, *, column_matching: bool = True
) -> GroupReference:
    if len(content) > MAX_BYTES:
        raise BoxError("GROUP_CHECK_LIMIT", "CSV exceeds independent check limit", 413)
    totals: dict[str, int] = {}
    rows = 0
    try:
        with io.TextIOWrapper(io.BytesIO(content), encoding="utf-8-sig", newline="") as source:
            records = csv.reader(source, strict=True)
            headers = next(records, [])
            if (
                not headers
                or len(headers) > 512
                or any(not header.strip() for header in headers)
                or len(set(headers)) != len(headers)
            ):
                raise _invalid()
            # Resolve independently from the original CSV, not the kernel or model.
            lookup = [h.strip() for h in headers] if column_matching else headers
            keys = (check.group_by, check.value.strip() if column_matching else check.value)
            if keys[0] == keys[1] or any(lookup.count(key) != 1 for key in keys):
                raise _invalid()
            by, amount = (lookup.index(key) for key in keys)
            for rows, row in enumerate(records, start=1):
                if len(row) != len(headers):
                    raise _invalid()
                key, value = row[by], row[amount]
                if (
                    not key
                    or len(key) > 256
                    or key != key.strip()
                    or any(c in key for c in "[]\n\r\x00")
                    or not INTEGER.fullmatch(value)
                ):
                    raise _invalid()
                totals[key] = totals.get(key, 0) + int(value)
                if len(totals) > MAX_GROUPS or rows > MAX_ROWS:
                    raise BoxError("GROUP_CHECK_LIMIT", "Too many groups or rows", 413)
    except (csv.Error, UnicodeError) as exc:
        raise _invalid() from exc
    if len(totals) < 2:
        raise _invalid()
    (winner, first), (_, second) = sorted(totals.items(), key=lambda item: -item[1])[:2]
    if first == second:
        raise _invalid()
    fields = {
        check.group_by: winner,
        "first": str(first),
        "second": str(second),
        "gap": str(first - second),
    }
    parts = tuple((name, field_digest({name: value})) for name, value in fields.items())
    return GroupReference(field_digest(fields), rows, len(totals), parts)
