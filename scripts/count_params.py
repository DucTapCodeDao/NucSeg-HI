"""Print the parameter count of every model config (goes into the results table, Mục 4.1).
STATUS: implemented (repo setup) — works once the models are implemented. Usage:
    python scripts/count_params.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # works without pip install -e

import yaml  # noqa: E402

from nucseg.models import build_model  # noqa: E402
from nucseg.utils.misc import count_parameters  # noqa: E402
from nucseg.utils.notimpl import NotImplementedYet  # noqa: E402


def main() -> None:
    cfg_dir = Path(__file__).resolve().parents[1] / "configs" / "model"
    for path in sorted(cfg_dir.glob("*.yaml")):
        model_cfg = yaml.safe_load(path.read_text(encoding="utf-8"))["model"]
        try:
            n = count_parameters(build_model(model_cfg))
            print(f"{path.stem:24s} {n / 1e6:8.2f} M")
        except NotImplementedYet as exc:
            print(f"{path.stem:24s}  not implemented yet ({exc})")
        except ImportError as exc:
            print(f"{path.stem:24s}  missing dependency ({exc})")


if __name__ == "__main__":
    main()
