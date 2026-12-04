"""Small helpers for the notebooks."""
import inspect
from pathlib import Path

from IPython.display import Markdown, display

from . import config


def show_source(obj) -> None:
    """Display the source of a function or class, with the file it lives in."""
    path = Path(inspect.getsourcefile(obj)).resolve().relative_to(config.PROJECT_ROOT).as_posix()
    display(Markdown(f"`{path}`\n```python\n{inspect.getsource(obj).rstrip()}\n```"))


def show_code(code: str, language: str = "sql") -> None:
    display(Markdown(f"```{language}\n{code.strip()}\n```"))
