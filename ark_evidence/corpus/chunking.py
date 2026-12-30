"""Structure-aware splitting for the Chinese Ark Markdown export.

Source line numbers are one-based and inclusive. Retrieval text is normalized,
while verbatim quotations must be read from the corresponding source spans.
"""

import re
from collections.abc import Iterator
from dataclasses import dataclass

from .sources import sha256_hex

HEADING = re.compile(r"^(#{1,6})\s+(.+)$")
FENCE = re.compile(r"^\s*(`{3,}|~{3,})")
PARAMETER_LABEL = re.compile(r"^\*\*([a-zA-Z_]\w*)\*\*\s+`.+?`.*\|")
MESSAGE_ROLE = re.compile(
    r"^((?:\u7cfb\u7edf|\u7528\u6237|\u6a21\u578b|\u5de5\u5177)\u6d88\u606f)\s+`object`"
)
EXAMPLE_LABEL = re.compile(
    r"^\*\*(Python|Go|Java|Curl|OpenAI SDK|Python - [^*]+|macOS|Linux|Windows_\w+|\u4e0d?\u542f\u7528\u4e25\u683c\u6a21\u5f0f|\u901a\u8fc7 ID \u7ba1\u7406\u4e0a\u4e0b\u6587)\*\*$"
)
TARGET_CHARS = 650
MAX_CODE_CHARS = 1800


@dataclass
class Block:
    start: int
    end: int
    kind: str
    text: str


def strip_markup(text: str) -> str:
    """Remove display markup outside fenced code, keeping link labels."""
    text = re.sub(r"!\[[^]]*\]\([^)]+\)", "", text)
    text = re.sub(r"\[([^]]+)\]\(https?://[^)]+\)", r"\1", text)
    text = re.sub(r"</?div\b[^>]*>", "", text)
    text = re.sub(r"(?:<br\s*/?>)+", " ", text, flags=re.I)
    text = re.sub(r"\\([-_*|>])", r"\1", text)
    return text.replace("\u200b", "").replace("**", "").strip()


def iter_blocks(lines: list[str]) -> Iterator[Block]:
    """Read whole code fences and tables before interpreting headings."""
    i = 0
    while i < len(lines):
        line, start = lines[i], i + 1
        i += 1
        if not line.strip():
            continue
        fence = FENCE.match(line)
        if fence:
            mark = fence[1]
            while i < len(lines) and lines[i].strip() != mark:
                i += 1
            if i == len(lines):
                raise ValueError(f"Unclosed code fence at line {start}")
            i += 1
            yield Block(start, i, "code", "\n".join(lines[start - 1 : i]))
        elif HEADING.match(line):
            yield Block(start, i, "heading", line)
        elif line.startswith("|") and i < len(lines) and re.fullmatch(r"\|[-: |]+\|", lines[i]):
            i += 1
            while i < len(lines) and lines[i].startswith("|"):
                i += 1
            yield Block(start, i, "table", line)
        elif line.strip() == "---":
            yield Block(start, i, "rule", "")
        else:
            yield Block(start, i, "paragraph", strip_markup(line))


def is_supported_section(slug: str, titles: list[str]) -> bool:
    """Keep developer setup, text, tools and HTTP troubleshooting together."""
    if slug == "quick-start":
        return bool(titles) and (len(titles) == 1 or titles[1] == "\u6587\u672c\u751f\u6210")
    if slug == "error-codes":
        return bool(titles) and titles[-1] in {
            "\u63a8\u7406\u9519\u8bef\u7801",
            "Seed World \u5b9e\u65f6\u4ea4\u4e92\u4f1a\u8bdd\u9519\u8bef\u7801",
            "HTTP \u9636\u6bb5\u9519\u8bef\u7801",
        }
    if slug == "function-calling":
        return not any(
            t
            in {
                "\u5b8c\u6574\u793a\u4f8b\u4ee3\u7801",
                "\u5b8c\u6574\u4ee3\u7801",
                "\u54cd\u5e94\u793a\u4f8b",
                "\u652f\u6301\u7684\u6a21\u578b",
            }
            for t in titles
        )
    if (
        slug == "traffic-burst-handling-best-practices"
        and "\u5b8c\u6574\u9879\u76ee\u4ee3\u7801" in titles
    ):
        return False
    return True


def split_cells(line: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<!\\)\|", line.strip()[1:-1])]


def group_table_rows(lines, block):
    """Treat blank leading cells as continuations, never invent missing values."""
    columns = list(map(strip_markup, split_cells(block.text)))
    if len(columns) != len(set(columns)):
        raise ValueError(f"Duplicate table header at line {block.start}")
    pending = None
    for n in range(block.start + 2, block.end + 1):
        values = split_cells(lines[n - 1])
        if len(values) != len(columns):
            raise ValueError(f"Table column count mismatch at line {n}")
        fields = {}
        for column, value in zip(columns, values, strict=True):
            # Ark serializes JSON examples in a single cell with per-line fences.
            if value.startswith("```"):
                value = value.replace("```", "").replace("<br>", "\n").strip()
            fields[column] = strip_markup(value) if "\n" not in value else value
        if values[0] and pending:
            yield pending
            pending = None
        if pending is None:
            pending = (n, [])
        pending[1].append(fields)
    if pending:
        yield pending


def make_chunk(metadata, headings, spans, body, kind, **fields):
    title_path = [metadata["title"]] + [name for _, name in headings]
    text = " > ".join(title_path) + "\n" + body
    key = (metadata["doc_id"] + "\n" + text).encode("utf-8")
    return dict(
        chunk_id=metadata["doc_id"] + "-" + sha256_hex(key)[:12],
        doc_id=metadata["doc_id"],
        title_path=title_path,
        title_lines=[i for i, _ in headings],
        source_url=metadata["url"],
        updated_at=metadata["updated_at"],
        fetched_at=metadata["fetched_at"],
        source_spans=spans,
        kind=kind,
        text=text,
        **fields,
    )


def split_table(metadata, headings, lines, block):
    if (
        "\u8f93\u51fa\u9884\u89c8" in block.text
        or "\u8f93\u51fa\u753b\u9762\u9884\u89c8" in block.text
    ):
        return
    is_error_table = metadata["doc_id"] == "error-codes" or "\u9519\u8bef\u7801" in block.text
    is_api_table = "\u5e94\u7528\u56de\u586b\u7684\u7ed3\u679c" in block.text
    groups = list(group_table_rows(lines, block))
    if not groups:
        return
    if not (is_error_table or is_api_table):
        groups = [(groups[0][0], [row for _, group in groups for row in group])]
    for start, rows in groups:
        spans = [[block.start, block.start + 1], [start, start + len(rows) - 1]]
        body = "\n\n".join("\n".join(f"{k}  {v}" for k, v in row.items() if v) for row in rows)
        if is_api_table:
            # The warning below the comparison table applies to every API row.
            for n in range(block.end + 1, min(block.end + 5, len(lines) + 1)):
                if "\u7a7a Schema" in lines[n - 1]:
                    spans.append([n, n])
                    body += "\n" + strip_markup(lines[n - 1])
                    break
        yield make_chunk(metadata, headings, spans, body, "table", rows=rows)


def split_section(metadata, lines, headings, items, cleaning_counts):
    slug = metadata["doc_id"]
    if not is_supported_section(slug, [t for _, t in headings]):
        cleaning_counts["excluded_sections"] += 1
        return
    pending, subheadings = [], []

    def emit_pending():
        if not pending:
            return
        content = "\n".join(part.text for part in pending)
        kind = "code" if any(part.kind == "code" for part in pending) else "text"
        if len(content) >= 30 or subheadings or "\u5f00\u901a\u6a21\u578b\u670d\u52a1" in content:
            spans = []
            for part in pending:
                if spans and not any(x.strip() for x in lines[spans[-1][1] : part.start - 1]):
                    spans[-1][1] = part.end
                else:
                    spans.append([part.start, part.end])
            yield make_chunk(metadata, headings + subheadings, spans, content, kind)
        else:
            cleaning_counts["short_fragments"] += 1
        pending.clear()

    for i, block in enumerate(items):
        line = lines[block.start - 1]
        if block.kind == "table":
            yield from emit_pending()
            yield from split_table(metadata, headings + subheadings, lines, block)
            continue
        if block.kind == "rule":
            if headings and headings[-1][1] == "\u5de5\u4f5c\u539f\u7406":
                break  # The rest is a series of incomplete code fragments.
            yield from emit_pending()
            continue
        if slug == "quick-start" and block.text == "\u63a8\u8350\u6a21\u578b":
            break  # Dynamic model cards cannot be interpreted as stable API specs.
        if (
            not block.text
            or block.text
            in {
                "\u53c2\u6570\u5b9a\u4e49\u7247\u6bb5",
                "\u89e3\u91ca",
                "\u9519\u8bef\u7801\u4fe1\u606f",
                "\u793a\u4f8b\u4ee3\u7801",
                "\u53c2\u6570\u8bf4\u660e",
                "\u7b56\u7565\u9009\u62e9\u5efa\u8bae",
            }
            or "\u7a7a Schema" in block.text
        ):
            cleaning_counts["removed_markup"] += 1
            continue
        if slug == "function-calling" and block.text.startswith(
            (
                "\u4ee5\u4e0b\u4ee5 Python Ark SDK \u67e5\u8be2",
                "\u8be5\u793a\u4f8b\u53ea\u5c55\u793a\u5de5\u5177\u53c2\u6570\u62fc\u63a5",
            )
        ):
            continue
        if block.kind == "code" and len(block.text) > MAX_CODE_CHARS:
            cleaning_counts["long_code_skipped"] += 1
            yield from emit_pending()
            continue
        if EXAMPLE_LABEL.match(line) or line.startswith(
            ("* Responses API \u4ee3\u7801\u793a\u4f8b", "* Chat API \u4ee3\u7801\u793a\u4f8b")
        ):
            yield from emit_pending()
            if (
                i + 1 < len(items)
                and items[i + 1].kind == "code"
                and len(items[i + 1].text) > MAX_CODE_CHARS
            ):
                continue
        pending_chars = sum(len(part.text) for part in pending)
        if slug == "chat-api":
            # The export uses bold parameters, not Markdown headings.
            field, role = PARAMETER_LABEL.match(line), MESSAGE_ROLE.match(line)
            following = items[i + 1].text if i + 1 < len(items) else ""
            if role:
                yield from emit_pending()
                subheadings = subheadings[:1] + [(block.start, role[1])]
            elif field:
                child = re.fullmatch(r"`[\w.]+`", following)
                if not child:
                    yield from emit_pending()
                    subheadings = [(block.start, field[1])]
                elif pending_chars >= TARGET_CHARS - 120:
                    yield from emit_pending()
        elif pending_chars + len(block.text) > TARGET_CHARS:
            # A short lead-in, caption or platform name belongs with its example.
            if (
                pending_chars > 100
                and len(block.text) > 48
                and not pending[-1].text.endswith("\uff1a")
            ):
                yield from emit_pending()
        pending.append(block)
    yield from emit_pending()


def split_document(metadata, lines, cleaning_counts):
    stack, items = [], []
    for block in iter_blocks(lines):
        if block.kind != "heading":
            items.append(block)
            continue
        if items:
            yield from split_section(
                metadata, lines, [entry for _, entry in stack], items, cleaning_counts
            )
            items = []
        level, title = HEADING.match(block.text).groups()
        while stack and stack[-1][0] >= len(level):
            stack.pop()
        stack.append((len(level), (block.start, strip_markup(title))))
    if items:
        yield from split_section(
            metadata, lines, [entry for _, entry in stack], items, cleaning_counts
        )
