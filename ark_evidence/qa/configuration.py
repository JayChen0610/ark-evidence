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
            abstain(
                "clarify",
                "Choose an operating system, shell and scope. Leave out credentials.",
                "missing",
            ),
            trace=trace,
        )
    if (
        platform not in SHELLS
        or shell not in SHELLS[platform]
        or scope not in SCOPES
        or (scope == "machine" and platform != "Windows")
    ):
        return dict(
            abstain(
                "refuse",
                "This combination of platform, shell and scope is unsupported. Check your selection.",
                "unsupported",
            ),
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
                raise ValueError("The source command has changed")
            commands.append(text)

        export = f'export ARK_API_KEY="{PLACEHOLDER}"'
        ps = f'$env:ARK_API_KEY = "{PLACEHOLDER}"'
        if scope == "session":
            if platform == "Windows":
                n, text = (130, "set ARK_API_KEY=" + PLACEHOLDER) if shell == "CMD" else (152, ps)
            else:
                n, text = (95, ps) if shell == "PowerShell" else (46, export)
            command(n, text)
            cite(
                f"Temporary {shell} variables on {platform} expire when this session closes.", 14, n
            )
        elif platform == "Windows":
            system = scope == "machine"
            label = (
                "a system variable with administrator privileges" if system else "a user variable"
            )
            if shell == "CMD":
                n = 142 if system else 139
                command(n, f'setx ARK_API_KEY "{PLACEHOLDER}"' + (" /m" if system else ""))
                cite(
                    "Set " + label + ". After setx, open a new Command Prompt window.",
                    n - 1,
                    n,
                    145,
                )
            else:
                n = 164 if system else 161
                target = "Machine" if system else "User"
                command(
                    n,
                    f'[Environment]::SetEnvironmentVariable("ARK_API_KEY", "{PLACEHOLDER}", "{target}")',
                )
                cite("Use Windows PowerShell to set " + label + ".", n - 1, n)
        elif shell == "PowerShell":
            command(110, ps)
            command(116, ". $profile")
            cite(
                "Append the first line to $profile, save it and run the second line or restart PowerShell.",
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
                f"Append the first line to {file_name}, save it and run the second line in your terminal.",
                loc,
                71,
                75,
                78,
                refresh,
            )
            cite(
                "Zsh reads this file at startup." if zsh else "Bash login shells read this file.",
                28 if zsh else 24,
            )
        if PLACEHOLDER not in commands[0]:
            raise ValueError("Missing placeholder")
        return dict(
            action="preview",
            claims=claims,
            commands=commands,
            evidence=[refs[n] for n in ids],
            trace=trace,
        )
    except (KeyError, ValueError, OSError, IndexError, StopIteration):
        return dict(
            abstain(
                "refuse",
                "The guide is missing or has changed. Check the snapshot before generating commands.",
                "source",
            ),
            trace=trace,
        )
