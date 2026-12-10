from importlib.machinery import PathFinder
from importlib.util import module_from_spec
import os
import sys
from pathlib import Path

_MARKER = Path("src/loftr/utils/full_config.py")


def activate_eloftr():
    override = os.environ.get("ELOFTR_ROOT")
    loaded = sys.modules.get("src")
    if loaded is not None:
        paths = tuple(Path(path).resolve() for path in getattr(loaded, "__path__", ()))
        if len(paths) != 1:
            raise ImportError(
                "The src namespace is already occupied by another package"
            )
        root = paths[0].parent
        if not (root / _MARKER).is_file() or (
            override and root != Path(override).resolve()
        ):
            raise ImportError(
                "The src namespace is already occupied by another checkout; use a separate process"
            )
        return root
    if override:
        root = Path(override).resolve()
    else:
        root = Path(__file__).resolve().parents[1] / "third_party" / "EfficientLoFTR"
        if not (root / _MARKER).is_file():
            root = Path.cwd() / "third_party" / "EfficientLoFTR"
    root = root.resolve()
    if not (root / _MARKER).is_file():
        raise FileNotFoundError(
            f"EfficientLoFTR submodule is not initialized: {root}; set ELOFTR_ROOT or run git submodule update --init --recursive"
        )
    spec = PathFinder.find_spec("src", [str(root)])
    if spec is None or spec.submodule_search_locations is None:
        raise ImportError(f"Invalid src package in {root}")
    spec.submodule_search_locations = [str(root / "src")]
    module = module_from_spec(spec)
    sys.modules["src"] = module
    try:
        if spec.loader is not None:
            spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop("src", None)
        raise
    return root
