"""Constrained tool. Read the documented example, never execute commands or accept a key."""

from functools import lru_cache

from ark_evidence.corpus.build import read_chunks, validate_chunk
from ark_evidence.qa.generation import abstain, citation_at, read_verified_source

GUIDE_SLUG = "environment-variable-configuration-guide"
# Command and explanatory line numbers are pinned to this Markdown revision.
GUIDE_SHA256 = "43f4bdefb112c6e1922f5ba3e92ec5bcb450f5889ab85c3533fc66578a4e2038"
PLACEHOLDER = "your-ark-api-key-here"
SHELLS = {
    "macOS": ("Zsh", "Bash", "PowerShell"),
    "Linux": ("Bash", "Zsh", "PowerShell"),
    "Windows": ("PowerShell", "CMD"),
}
SCOPES = ("session", "user", "machine")


@lru_cache(maxsize=1)
def load_guide():
    meta, lines = read_verified_source(GUIDE_SLUG)
    if meta["sha256"] != GUIDE_SHA256:
        raise ValueError("Unsupported guide revision")
    entries = {}
    for row in read_chunks():
        if row["doc_id"] != GUIDE_SLUG:
            continue
        validate_chunk(row, meta, lines)
        for a, b in row["source_spans"]:
            for n in range(a, b + 1):
                if lines[n - 1].strip():
                    entries[n] = citation_at(row, n)
    return entries


def preview_configuration(platform="", shell="", scope=""):
    trace = {"tool": "preview_ark_key", "args": {}, "executed": False}
    if not platform or not shell or not scope:
        return dict(
            abstain("clarify", "请选操作系统、终端和生效范围。无需输入密钥。", "missing"),
            trace=trace,
        )
    if (
        platform not in SHELLS
        or shell not in SHELLS[platform]
        or scope not in SCOPES
        or (scope == "machine" and platform != "Windows")
    ):
        return dict(
            abstain("refuse", "工具不支持这组平台、终端和范围。请核对所选条件。", "unsupported"),
            trace=trace,
        )
    trace["args"] = dict(platform=platform, shell=shell, scope=scope)
    try:
        refs = load_guide()
        ids, commands, claims = [], [], []

        def cite(msg, *numbers):
            positions = []
            for n in numbers:
                if n not in ids:
                    ids.append(n)
                positions.append(ids.index(n) + 1)
            claims.append(dict(text=msg, refs=positions))

        def command(n, expected):
            text = refs[n]["quote"].strip()
            if text != expected:
                raise ValueError("原文命令已变化")
            commands.append(text)

        export = f'export ARK_API_KEY="{PLACEHOLDER}"'
        ps = f'$env:ARK_API_KEY = "{PLACEHOLDER}"'
        if scope == "session":
            if platform == "Windows":
                n, text = (130, "set ARK_API_KEY=" + PLACEHOLDER) if shell == "CMD" else (152, ps)
            else:
                n, text = (95, ps) if shell == "PowerShell" else (46, export)
            command(n, text)
            cite(f"{platform} 的 {shell} 临时变量只在当前终端会话有效，关闭后失效。", 14, n)
        elif platform == "Windows":
            system = scope == "machine"
            label = "系统变量，需要管理员权限" if system else "用户变量"
            if shell == "CMD":
                n = 142 if system else 139
                command(n, f'setx ARK_API_KEY "{PLACEHOLDER}"' + (" /m" if system else ""))
                cite("设置" + label + "。setx 写入后需新开命令提示符窗口。", n - 1, n, 145)
            else:
                n = 164 if system else 161
                target = "Machine" if system else "User"
                command(
                    n,
                    f'[Environment]::SetEnvironmentVariable("ARK_API_KEY", "{PLACEHOLDER}", "{target}")',
                )
                cite("在 Windows PowerShell 中设置" + label + "。", n - 1, n)
        elif shell == "PowerShell":
            command(110, ps)
            command(116, ". $profile")
            cite(
                "把第一行加入 PowerShell 配置文件 $profile，保存后在终端执行第二行或重启 PowerShell。",
                104,
                107,
                110,
                113,
                116,
            )
        else:
            zsh = shell == "Zsh"
            file_name = "~/.zshenv" if zsh else "~/.bash_profile"
            loc, refresh = (65, 82) if zsh else (68, 85)
            command(75, export)
            command(refresh, "source " + file_name)
            cite(
                f"把第一行写入 {file_name} 末尾，保存后在终端执行第二行。", loc, 71, 75, 78, refresh
            )
            cite(
                "Zsh 每次启动都会加载此文件。" if zsh else "Bash 登录 Shell 会加载此文件。",
                28 if zsh else 24,
            )
        if PLACEHOLDER not in commands[0]:
            raise ValueError("占位符缺失")
        return dict(
            action="preview",
            claims=claims,
            commands=commands,
            evidence=[refs[n] for n in ids],
            trace=trace,
        )
    except (KeyError, ValueError, OSError, IndexError, StopIteration):
        return dict(
            abstain("refuse", "配置指南缺失或版本不匹配，已停止生成。请先核对快照。", "source"),
            trace=trace,
        )
