"""Shared paths for the India Military Dashboard project."""
import os

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


def _is_writable(directory):
    try:
        os.makedirs(directory, exist_ok=True)
        test_file = os.path.join(directory, ".write_test")
        with open(test_file, "w", encoding="utf-8") as handle:
            handle.write("ok")
        os.remove(test_file)
        return True
    except OSError:
        return False


def get_data_dir():
    """Return a writable data directory (project data/ or local AppData fallback)."""
    candidates = [
        os.path.join(PROJECT_ROOT, "data"),
        os.path.join(
            os.environ.get("LOCALAPPDATA", os.path.expanduser("~")),
            "india-military-dashboard",
            "data",
        ),
    ]
    for directory in candidates:
        if _is_writable(directory):
            return directory
    raise RuntimeError("No writable data directory found")


def get_models_dir():
    """Return a writable models directory (project models/ or local AppData fallback)."""
    candidates = [
        os.path.join(PROJECT_ROOT, "models"),
        os.path.join(
            os.environ.get("LOCALAPPDATA", os.path.expanduser("~")),
            "india-military-dashboard",
            "models",
        ),
    ]
    for directory in candidates:
        if _is_writable(directory):
            return directory
    raise RuntimeError("No writable models directory found")
