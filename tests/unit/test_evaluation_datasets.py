"""Datasets from suites, Python, and JSONL files."""

import json
import os

import pytest

from agentguard.evaluation import datasets
from agentguard.evaluation.datasets import (
    CaseDataset,
    Dataset,
    DatasetChangedError,
    JsonlDataset,
    SuiteDataset,
    load_dataset,
)
from agentguard.testing import AgentTestCase, AgentTestSuite, DefinitionError

ASSERTION = {"type": "tool_called", "name": "add"}
CASES = [
    {"id": "a", "input": "é\u2028", "assertions": [{"type": "tool_called", "name": "sub"}]},
    {"id": "b", "input": {"x": 1.5}, "expected_output": None, "config": {"k": 2}},
]
DEFAULTS = {"assertions": [ASSERTION], "config": {"k": 1, "z": 0}}


def write(path, *lines, end="\n"):
    path.write_bytes(
        b"".join(
            (line if isinstance(line, bytes) else json.dumps(line, ensure_ascii=False).encode())
            + end.encode()
            for line in lines
        )
    )
    return path


def problems(path, **options):
    with pytest.raises(DefinitionError) as caught:
        JsonlDataset(path, **options)
    assert str(caught.value).startswith(f"{path}: ")
    return caught.value.problems


def test_the_same_cases_have_the_same_fingerprint_in_every_form(tmp_path) -> None:
    document = {"name": "s", "version": "2", "metadata": {"m": 1}, **DEFAULTS, "cases": CASES}
    (tmp_path / "s.json").write_text(json.dumps(document), encoding="utf-8")
    header = {"dataset": {"name": "s", "version": "2", "metadata": {"m": 1}, **DEFAULTS}}
    suite = load_dataset(tmp_path / "s.json")
    lines = load_dataset(str(write(tmp_path / "s.JSONL", header, *CASES)))
    python = CaseDataset("s", list(suite), version="2", metadata={"m": 1})
    lazy = CaseDataset("s", lambda: iter(suite), version="2", metadata={"m": 1})
    assert suite.info == lines.info == python.info == lazy.info
    assert (suite.info.name, suite.info.version, suite.info.cases) == ("s", "2", 2)
    for dataset in (suite, lines, python, lazy):
        assert isinstance(dataset, Dataset)
        for _ in range(2):
            assert [case.fingerprint for case in dataset] == [case.fingerprint for case in suite]
    first, second = lines
    assert [item.name for item in first.assertions] == ["add", "sub"]
    assert second.config == {"k": 2, "z": 0} and second.has_expected_output


def test_fingerprint_depends_on_content_and_order_only() -> None:
    a, b = (AgentTestCase(id=name, input=name) for name in "ab")

    def fingerprint(*cases):
        return CaseDataset("x", cases).info.fingerprint

    assert fingerprint(a, b) == fingerprint(a.model_copy(update={"description": "d"}), b)
    assert fingerprint(a, b) != fingerprint(b, a)
    assert fingerprint(a, b) != fingerprint(a)
    assert fingerprint(a, b) != fingerprint(a, b.model_copy(update={"input": "c"}))


def test_jsonl_without_header_with_bom_blank_lines_and_crlf(tmp_path) -> None:
    path = write(tmp_path / "my.ndjson", b"\xef\xbb\xbf", b"  ", *CASES, b"", end="\r\n")
    dataset = load_dataset(path)
    assert (dataset.info.name, dataset.info.version, dataset.info.cases) == ("my", None, 2)
    assert [case.id for case in dataset] == ["a", "b"]


def test_header_after_blank_lines_and_without_name(tmp_path) -> None:
    dataset = JsonlDataset(write(tmp_path / "d.jsonl", b"", {"dataset": DEFAULTS}, *CASES))
    assert dataset.info.name == "d"
    assert next(iter(dataset)).config == {"k": 1, "z": 0}


def test_all_mistakes_are_reported_with_their_lines(tmp_path) -> None:
    path = write(
        tmp_path / "d.jsonl",
        {"dataset": {"nam": "x"}},
        {"id": "a"},
        b"",
        b'{"id": "b",}',
        {"id": "a"},
        b'{"id": "\xff"}',
        b"[1]",
        {"id": "c", "assertions": [{"type": "nope"}]},
        {"dataset": {"name": "late"}},
        b'{"id": "d", "id": "e"}',
    )
    found = problems(path)
    assert [problem.split(": ")[0] for problem in found] == [
        f"line {number}" for number in (1, 4, 5, 6, 7, 8, 9, 10)
    ]
    assert "dataset.nam" in found[0]
    assert "not JSON" in found[1] and "at column" in found[1] and "line 1," not in found[1]
    assert found[2] == "line 5: duplicate case ID 'a'"
    assert found[3] == "line 6: not UTF-8"
    assert "assertions.0: unknown assertion type 'nope'" in found[5]
    assert found[6] == "line 9: only the first line can describe the dataset"
    assert "'id' occurs twice" in found[7]


def test_number_of_reported_mistakes_is_limited(tmp_path) -> None:
    found = problems(write(tmp_path / "d.jsonl", *[b"{"] * 1000))
    assert len(found) == datasets.MAX_PROBLEMS + 1
    assert found[-1] == "there are more mistakes"
    assert len(problems(write(tmp_path / "e.jsonl", *[b"{"] * 20))) == datasets.MAX_PROBLEMS


def test_too_long_line_is_skipped(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(datasets, "MAX_LINE_BYTES", 50)
    path = write(tmp_path / "d.jsonl", {"id": "a"}, {"id": "b", "input": "x" * 180}, b"{")
    found = problems(path)
    assert found[0] == "line 2: longer than 50 bytes"
    assert found[1].startswith("line 3: ") and len(found) == 2


@pytest.mark.parametrize("lines", [(), (b"",), ({"dataset": {"name": "x"}},)])
def test_empty_file(tmp_path, lines) -> None:
    assert problems(write(tmp_path / "d.jsonl", *lines)) == ["there must be at least one case"]


def test_custom_functions(tmp_path) -> None:
    custom = {"type": "custom", "name": "f"}
    path = write(tmp_path / "d.jsonl", {"dataset": {"assertions": [custom]}}, {"id": "a"})
    assert "no assertion function 'f'" in problems(path)[0]
    (case,) = load_dataset(path, functions={"f": lambda execution: True})
    assert case.assertions[0].name == "f"


@pytest.mark.parametrize(
    "lines",
    [
        [CASES[0], {**CASES[1], "input": 0}],
        [CASES[0]],
        [*CASES, {"id": "c"}],
        [CASES[1], CASES[0]],
        [{"dataset": {"version": "3"}}, *CASES],
        [*CASES, b"{"],
        [],
    ],
)
def test_changed_file_yields_nothing(tmp_path, lines) -> None:
    path = write(tmp_path / "d.jsonl", *CASES)
    dataset = JsonlDataset(path)
    write(path, *lines)
    with pytest.raises(DatasetChangedError, match="changed after it was validated"):
        next(iter(dataset))


def test_touched_file_is_still_valid(tmp_path) -> None:
    dataset = JsonlDataset(write(tmp_path / "d.jsonl", *CASES))
    os.utime(tmp_path / "d.jsonl", ns=(1, 1))
    assert len(list(dataset)) == 2


def test_unnoticed_change_stops_before_the_changed_case(tmp_path) -> None:
    path = write(tmp_path / "d.jsonl", *CASES)
    dataset, before = JsonlDataset(path), path.stat()
    path.write_bytes(path.read_bytes().replace(b"1.5", b"2.5"))
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    cases = iter(dataset)
    assert next(cases).id == "a"
    with pytest.raises(DatasetChangedError, match="case 2 is not the one"):
        next(cases)


def test_python_cases_that_change_between_iterations() -> None:
    cases = [AgentTestCase(id="a"), AgentTestCase(id="b")]
    dataset = CaseDataset("x", lambda: iter(cases))
    cases.append(AgentTestCase(id="c"))
    with pytest.raises(DatasetChangedError, match="case 3"):
        list(dataset)
    del cases[1:]
    with pytest.raises(DatasetChangedError, match="1 cases instead of 2"):
        list(dataset)


def test_invalid_python_cases() -> None:
    case = AgentTestCase(id="a")
    with pytest.raises(DefinitionError) as caught:
        CaseDataset("x", [case, case, {"id": "b"}])
    assert caught.value.problems == [
        "case 2: duplicate case ID 'a'",
        "case 3: is not an AgentTestCase",
    ]
    with pytest.raises(DefinitionError, match="at least one case"):
        CaseDataset("x", list)


def test_unknown_suffix_and_missing_file(tmp_path) -> None:
    with pytest.raises(DefinitionError, match="must end in"):
        load_dataset(tmp_path / "d.yaml")
    for name in ("d.json", "d.jsonl"):
        with pytest.raises(OSError):
            load_dataset(tmp_path / name)


def test_suite_dataset_uses_a_selection() -> None:
    suite = AgentTestSuite(name="s", cases=(AgentTestCase(id="a"), AgentTestCase(id="b")))
    dataset = SuiteDataset(suite.select(ids=("b",)))
    assert dataset.info.cases == 1
    assert dataset.info.fingerprint == CaseDataset("t", [suite.cases[1]]).info.fingerprint
