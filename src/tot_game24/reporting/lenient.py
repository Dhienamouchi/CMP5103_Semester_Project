"""Post-hoc answer reading, shared by scripts/make_results.py and the dashboard. It never changes the strict score."""
import re


def lenient(text: str) -> str:
    """Sensitivity check only: the LAST four-number expression in a reply, after undoing Markdown
    and typographic operators. It never searches for a correct one."""
    for a, b in (("**", ""), ("\\(", " "), ("\\)", " "), ("\\times", "*"), ("\u00d7", "*"), ("\u00f7", "/"), ("\u2212", "-"),
                 ("\u2013", "-"), ("\\div", "/")):
        text = text.replace(a, b)
    found = [m.strip() for m in re.findall(r"[0-9(][0-9+\-*/() ]*[0-9)]", text)]
    found = [m for m in found if len(re.findall(r"\d+", m)) == 4]
    return found[-1] if found else ""
