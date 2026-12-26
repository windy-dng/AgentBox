"""A trusted CSV oracle catches errors even when the model repeats its output faithfully."""

import asyncio
import csv
import io
import random
from pathlib import Path

import pytest
from pydantic import ValidationError
from test_agent import SequenceSession

from agentbox.agent.codeact import CodeAct
from agentbox.agent.execution_evidence import field_digest
from agentbox.agent.group_sums import MAX_BYTES, MAX_ROWS, GroupSumCheck, reference
from agentbox.agent.llm_client import ScriptedLLM
from agentbox.analyze import input_report, prepare
from agentbox.api.schemas import Job
from agentbox.config import Settings
from agentbox.errors import BoxError

CHECK = GroupSumCheck(group_by="region", value="amount")
JOB = Job(question="Which group won?", files=["sales.csv"], group_sum_check=CHECK)
DATA = prepare(Path("examples"), JOB, MAX_BYTES)
GOOD = "@region[East]\n@first[52]\n@second[43]\n@gap[9]"
WRONG = GOOD.replace("gap[9]", "gap[10]")
CELL = "```python\nprint(fields)\n```"
FINAL = "FINAL ANSWER: "


def test_cli_check_only_reports_counts():
    assert JOB.require_evidence and JOB.format == CHECK.answer_format
    summary = input_report(JOB, DATA)
    assert summary["model_calls"] == 0 and summary["group_sum_check"] == {"rows": 4, "groups": 2}
    assert "East" not in str(summary) and "gap" not in str(summary)


def test_different_dataset_and_integer_precision():
    spec = GroupSumCheck(group_by="category", value="quantity")
    blob = (
        '\ufeffcategory,quantity\r\nNorth,-7\r\n"East,East",9007199254740993\r\n'
        "South,20\r\nSouth,-6\r\nNorth,2\r\n"
    ).encode()
    result = reference(spec, blob)
    assert result.groups == 3 and result.rows == 5
    assert result.digest == field_digest(
        {
            "category": "East,East",
            "first": "9007199254740993",
            "second": "14",
            "gap": "9007199254740979",
        }
    )


def test_group_totals_are_exact_and_order_independent():
    # Each input fits the per-value contract. The winning total exceeds signed int64.
    amount = 999_999_999_999_999_999
    rows = [("东北,一部", amount)] * 10 + [("001", -7), ("001", 1), ("002", -6)]
    expected = field_digest(
        {
            "region": "东北,一部",
            "first": str(10 * amount),
            "second": "-6",
            "gap": str(10 * amount + 6),
        }
    )
    rng = random.Random(42)
    for _ in range(8):
        rng.shuffle(rows)
        output = io.StringIO(newline="")
        writer = csv.writer(output)
        writer.writerow(["amount", "region"])
        writer.writerows((f"{value:+d}", name) for name, value in rows)
        ref = reference(CHECK, output.getvalue().encode("utf-8-sig"))
        assert (ref.rows, ref.groups, ref.digest) == (13, 3, expected)


def test_all_negative_groups_keep_lexical_winner():
    data = b"region,amount\n001,-7\n1,-10\n002,-11\n"
    ref = reference(CHECK, data)
    assert ref.groups == 3
    assert ref.digest == field_digest({"region": "001", "first": "-7", "second": "-10", "gap": "3"})


def test_row_limit_is_inclusive():
    full = b"region,amount\nB,2\n" + b"A,1\n" * (MAX_ROWS - 1)
    assert reference(CHECK, full).rows == MAX_ROWS
    with pytest.raises(BoxError) as exc:
        reference(CHECK, full + b"B,1\n")
    assert exc.value.code == "GROUP_CHECK_LIMIT"


@pytest.mark.parametrize(
    "data",
    [
        b"region,amount\nEast,1\nWest,1\n",
        b"region,amount\nWest,1\n",
        b"region,amount\nEast,2.1\nWest,1\n",
        b"region,amount\nEast,2e1\nWest,1\n",
        b"region,amount\nEast,\nWest,1\n",
        b"region,amount\nEast,1\n,2\n",
        b"region,amount\nEast,1\nWest,2,3\n",
        b"region,amount,amount\nEast,1,3\nWest,2,4\n",
        b"city,amount\nEast,1\nWest,2\n",
        b"region,amount\nEast,1\nWest,\xff\n",
        b'region,amount\nEast,1\n"West,2\n',
        b"region,amount\nEast,1\nWest,1234567890123456789\n",
    ],
)
def test_unsupported_csv_is_rejected(data):
    with pytest.raises(BoxError) as exc:
        reference(CHECK, data)
    assert exc.value.code == "INVALID_GROUP_INPUT"


def test_bounded_oracle():
    with pytest.raises(BoxError) as exc:
        reference(CHECK, b"x" * (MAX_BYTES + 1))
    assert exc.value.status == 413
    with pytest.raises(BoxError) as exc:
        reference(CHECK, ("region,amount\n" + "".join(f"g{i},1\n" for i in range(10001))).encode())
    assert exc.value.code == "GROUP_CHECK_LIMIT"


def test_schema_validates_scope_and_prevents_caller_supplied_answer():
    for files in ([], ["x.xlsx"], ["x.csv", "y.csv"]):
        with pytest.raises(ValidationError):
            Job(question="query", files=files, group_sum_check=CHECK)
    with pytest.raises(ValidationError):
        Job(question="query", files=JOB.files, group_sum_check=CHECK, format="@total[value]")
    with pytest.raises(ValidationError):
        GroupSumCheck(group_by="first", value="quantity")
    with pytest.raises(ValidationError):
        GroupSumCheck(group_by="city", value="city", expected="London")
    with pytest.raises(ValidationError):
        GroupSumCheck(group_by="city", value="total", expected="London")


def test_reference_mismatch_never_leaks_expected_answer_to_model():
    box = SequenceSession(
        {"status": "ok", "stdout": "sample"},
        {"status": "ok", "stdout": WRONG},
        {"status": "ok", "stdout": GOOD},
    )
    llm = ScriptedLLM([CELL, FINAL + WRONG, CELL, FINAL + GOOD])
    result = asyncio.run(
        CodeAct(Settings(agent_mode="codeblock"), llm).run(
            box, JOB.model_dump(exclude_none=True), inputs=DATA
        )
    )
    assert result["verification"] == "group_sum_matched" and result["evidence_step"] == 3
    assert result["evidence_corrections"] == 1
    assert result["trace"][1]["status"] == "group_sum_mismatch"
    assert "独立复算" in llm.calls[2]["messages"][-1]["content"]
    assert "未通过的字段为 gap。" in llm.calls[2]["messages"][-1]["content"]
    assert "gap = first - second" in llm.calls[2]["messages"][-1]["content"]
    assert "@gap[9]" not in str(llm.calls[:3])
    assert result["answer"] == GOOD


def test_field_hint_only_includes_roles_and_no_untrusted_column_name():
    check = GroupSumCheck(group_by="malicious_header", value="n")
    ref = reference(check, b"malicious_header,n\nprivate_group,2037\nnext,1024\n")
    fields = {"malicious_header": "wrong", "first": "2000", "second": "1024", "gap": "1013"}
    note = ref.mismatch_hint(fields)
    assert "第一名分组名称、first。" in note
    assert not any(
        value in note for value in ("malicious_header", "private_group", "2037", "1024", "1013")
    )
    assert not any(value in str(ref) for value in ("private_group", "'2037'", "'1024'"))
    assert ref.mismatch_hint({**fields, "malicious_header": "private_group", "first": "2037"}) == ""


def test_unrepaired_reference_mismatch_stops_without_answer():
    box = SequenceSession({"status": "ok"}, {"status": "ok", "stdout": WRONG})
    llm = ScriptedLLM([CELL, FINAL + WRONG, FINAL + WRONG])
    result = asyncio.run(
        CodeAct(Settings(agent_mode="codeblock"), llm).run(
            box, JOB.model_dump(exclude_none=True), inputs=DATA
        )
    )
    assert result["verification"] == "unverified"
    assert result["error"] == "group_sum_mismatch" and result["status"] == "failed"
    assert result["answer"] == "" and result["evidence_step"] is None


def test_direct_run_requires_original_input():
    with pytest.raises(ValueError, match="original CSV"):
        asyncio.run(
            CodeAct(Settings(), ScriptedLLM([])).run(
                SequenceSession(), JOB.model_dump(exclude_none=True)
            )
        )
