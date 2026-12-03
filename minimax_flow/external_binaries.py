import os
import shutil
from pathlib import Path


def engine_binary(name):
    configured = os.environ.get("TENGEN_" + name.upper() + "_BIN")
    return Path(configured or shutil.which(name) or (Path(__file__).resolve().parents[1] / "engines" / name / name))
