"""Load prompt templates from the prompts/ folder (committed to Git, as the assignment asks).

Templates use $placeholders (Python's string.Template), so JSON braces { } are never a problem.
"""

from string import Template

from forgeai.config import get_settings


def load_prompt(name: str, **values: object) -> str:
    """Read prompts/<name>.md and fill in its $placeholders."""
    path = get_settings().prompts_dir / f"{name}.md"
    if not path.exists():
        raise FileNotFoundError(f"Prompt template not found: {path}")
    template = Template(path.read_text(encoding="utf-8"))
    return template.substitute({key: str(value) for key, value in values.items()})
