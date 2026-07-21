# -*- coding: utf-8 -*-
"""专家知识 Excel 解析与 Markdown 转换。

当前专家知识表以一行表示一条知识记录，固定包含九个字段：
数据、数据来源属性、每个数据一个库、基础数据库、事件、事件属性、
管理知识、经验知识、对应事件解释。

支持旧版 ``.xls`` 文件。每条有效记录转换为一个一级 Markdown 知识单元，
九个字段转换为该知识单元下的二级标题。
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "expert_processor.json"


EXPERT_HEADERS = [
    "数据",
    "数据来源属性",
    "每个数据一个库",
    "基础数据库",
    "事件",
    "事件属性",
    "管理知识",
    "经验知识",
    "对应事件解释",
]


@dataclass(frozen=True)
class ExpertKnowledgeRecord:
    """专家知识表中的一条有效记录。"""

    record_id: int
    source_row: int
    values: tuple[str, ...]

    def __post_init__(self) -> None:
        if len(self.values) != len(EXPERT_HEADERS):
            raise ValueError(f"专家知识记录必须包含 {len(EXPERT_HEADERS)} 个字段")

    def as_dict(self) -> dict[str, str | int]:
        result: dict[str, str | int] = {
            "record_id": self.record_id,
            "source_row": self.source_row,
        }
        result.update(dict(zip(EXPERT_HEADERS, self.values)))
        return result

    @property
    def data_name(self) -> str:
        return self.values[0]

    @property
    def event_name(self) -> str:
        return self.values[4]


@dataclass(frozen=True)
class ExpertWorkbook:
    """完成解析后的专家知识工作簿。"""

    source_path: Path
    sheet_name: str
    records: tuple[ExpertKnowledgeRecord, ...]
    overall_notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExpertProcessorConfig:
    """专家知识转换任务配置。"""

    input_path: Path
    output_path: Path | None
    sheet_index: int = 0


def _resolve_project_path(value: str) -> Path:
    """将配置中的相对路径按项目根目录解析。"""
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def load_expert_config(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
) -> ExpertProcessorConfig:
    """读取专家知识转换配置；其中相对路径均相对于项目根目录。"""
    path = Path(config_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"专家知识转换配置不存在：{path}")

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"专家知识转换配置不是有效 JSON：{path}（{exc}）") from exc

    if not isinstance(raw, dict):
        raise ValueError(f"专家知识转换配置必须是 JSON 对象：{path}")

    input_value = raw.get("input_path")
    if not isinstance(input_value, str) or not input_value.strip():
        raise ValueError("专家知识转换配置中的 input_path 必须是非空字符串")

    output_value = raw.get("output_path")
    if output_value is not None and (
        not isinstance(output_value, str) or not output_value.strip()
    ):
        raise ValueError("专家知识转换配置中的 output_path 必须是非空字符串或 null")

    sheet_index = raw.get("sheet_index", 0)
    if not isinstance(sheet_index, int) or isinstance(sheet_index, bool) or sheet_index < 0:
        raise ValueError("专家知识转换配置中的 sheet_index 必须是非负整数")

    return ExpertProcessorConfig(
        input_path=_resolve_project_path(input_value),
        output_path=_resolve_project_path(output_value) if output_value else None,
        sheet_index=sheet_index,
    )


def _cell_text(value: object) -> str:
    """将 Excel 单元格统一转换成干净文本。"""
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).replace("\r\n", "\n").replace("\r", "\n").strip()


def _load_xls_rows(path: Path, sheet_index: int = 0) -> tuple[str, List[List[str]]]:
    """使用 xlrd 读取旧版 .xls 文件。"""
    try:
        import xlrd
    except ImportError as exc:
        raise RuntimeError(
            "读取 .xls 需要 xlrd，请先执行：python -m pip install -r requirements.txt"
        ) from exc

    workbook = xlrd.open_workbook(str(path), on_demand=True)
    try:
        if sheet_index < 0 or sheet_index >= workbook.nsheets:
            raise IndexError(
                f"工作表索引越界：{sheet_index}，当前文件共有 {workbook.nsheets} 个工作表"
            )
        sheet = workbook.sheet_by_index(sheet_index)
        rows = [
            [_cell_text(sheet.cell_value(row, col)) for col in range(sheet.ncols)]
            for row in range(sheet.nrows)
        ]
        return sheet.name, rows
    finally:
        workbook.release_resources()


def _validate_headers(header_row: Sequence[str]) -> None:
    actual = list(header_row[: len(EXPERT_HEADERS)])
    if actual != EXPERT_HEADERS:
        differences = [
            f"第 {index + 1} 列应为“{expected}”，实际为“{actual_value}”"
            for index, (expected, actual_value) in enumerate(
                zip(EXPERT_HEADERS, actual + [""] * (len(EXPERT_HEADERS) - len(actual)))
            )
            if expected != actual_value
        ]
        raise ValueError("专家知识表头不符合预期：" + "；".join(differences))


def parse_expert_excel(
    input_path: str | Path,
    sheet_index: int = 0,
) -> ExpertWorkbook:
    """解析专家知识 Excel，提取有效记录和文档级总体说明。

    判定规则：
    - 前九列中至少有两个非空字段时，视为一条有效知识记录；
    - 只有第一列有内容时，视为文档级说明；
    - 全空行直接忽略。
    """
    path = Path(input_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"专家知识文件不存在：{path}")
    if path.suffix.lower() != ".xls":
        raise ValueError(f"当前处理器仅支持旧版 .xls 文件：{path.name}")

    sheet_name, rows = _load_xls_rows(path, sheet_index=sheet_index)
    if not rows:
        raise ValueError(f"专家知识文件为空：{path}")

    _validate_headers(rows[0])
    records: list[ExpertKnowledgeRecord] = []
    overall_notes: list[str] = []

    for excel_row_number, row in enumerate(rows[1:], start=2):
        values = tuple((row + [""] * len(EXPERT_HEADERS))[: len(EXPERT_HEADERS)])
        non_empty_count = sum(bool(value) for value in values)
        if non_empty_count == 0:
            continue
        if non_empty_count == 1 and values[0]:
            overall_notes.append(values[0])
            continue

        records.append(
            ExpertKnowledgeRecord(
                record_id=len(records) + 1,
                source_row=excel_row_number,
                values=values,
            )
        )

    if not records:
        raise ValueError(f"未从专家知识文件中解析出有效记录：{path}")

    return ExpertWorkbook(
        source_path=path,
        sheet_name=sheet_name,
        records=tuple(records),
        overall_notes=tuple(overall_notes),
    )


def render_expert_markdown(
    workbook: ExpertWorkbook,
    title: str | None = None,
    empty_text: str = "暂无",
) -> str:
    """将专家知识工作簿渲染为适合后续索引的 Markdown。"""
    document_title = title or workbook.source_path.stem
    lines = [f"# {document_title}", ""]

    if workbook.overall_notes:
        lines.extend(["## 总体说明", ""])
        for note in workbook.overall_notes:
            lines.extend([note, ""])

    for record in workbook.records:
        lines.extend([f"# {record.record_id} 专家知识记录", ""])
        for field_number, (header, value) in enumerate(
            zip(EXPERT_HEADERS, record.values),
            start=1,
        ):
            lines.extend(
                [
                    f"## {record.record_id}.{field_number} {header}",
                    "",
                    value or empty_text,
                    "",
                ]
            )

    return "\n".join(lines).rstrip() + "\n"


def convert_expert_excel_to_markdown(
    input_path: str | Path,
    output_path: str | Path | None = None,
    sheet_index: int = 0,
) -> tuple[Path, ExpertWorkbook]:
    """解析专家知识 Excel 并写入 UTF-8 Markdown 文件。"""
    workbook = parse_expert_excel(input_path, sheet_index=sheet_index)
    destination = (
        Path(output_path).expanduser().resolve()
        if output_path
        else workbook.source_path.with_suffix(".md")
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(render_expert_markdown(workbook), encoding="utf-8")
    return destination, workbook


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="将专家知识 .xls 转换为 Markdown")
    parser.add_argument("input", nargs="?", help="输入的专家知识 .xls 文件；默认读取配置")
    parser.add_argument("-o", "--output", help="输出 .md 路径；默认读取配置")
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help=f"配置文件路径，默认：{DEFAULT_CONFIG_PATH}",
    )
    parser.add_argument("--sheet-index", type=int, help="工作表序号；默认读取配置")
    args = parser.parse_args(list(argv) if argv is not None else None)

    config = load_expert_config(args.config)
    use_configured_input = args.input is None
    input_path = config.input_path if use_configured_input else args.input
    output_path = (
        args.output
        if args.output is not None
        else config.output_path if use_configured_input else None
    )
    sheet_index = config.sheet_index if args.sheet_index is None else args.sheet_index

    output, workbook = convert_expert_excel_to_markdown(
        input_path=input_path,
        output_path=output_path,
        sheet_index=sheet_index,
    )
    print(f"转换完成：{len(workbook.records)} 条有效记录")
    print(f"输出文件：{output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
