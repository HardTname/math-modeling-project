"""Markdown report assembly."""

from __future__ import annotations

from pathlib import Path

from campus_social.native_loader import native_status_text


def write_overall_summary(output_dir: Path, sections: dict[str, str]) -> None:
    """Write the final combined summary.md."""

    parts = [
        "# 校园社交平台好友关系与社交价值分析",
        "",
        f"Native 状态: {native_status_text()}",
        "",
    ]
    for name, text in sections.items():
        parts.append(f"## {name}")
        parts.append("")
        lines = text.strip().splitlines()
        if lines and lines[0].startswith("#"):
            lines = lines[1:]
        parts.append("\n".join(lines).strip())
        parts.append("")

    (output_dir / "summary.md").write_text("\n".join(parts).strip() + "\n", encoding="utf-8")
