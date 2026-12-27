"""Output locations for this week, independent of the shell working directory."""
from pathlib import Path


def default_output_dir(run_name: str) -> Path:
    code_dir = Path(__file__).resolve().parent
    # Week-first layout; standalone copies keep their outputs alongside code.
    week_dir = code_dir.parent if code_dir.name == "code" else code_dir
    return week_dir / "visualization" / run_name
