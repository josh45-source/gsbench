"""gsbench has been renamed to genopick.

This final gsbench release re-exports genopick: ``import gsbench.models``
returns ``genopick.models``, and so on for every submodule. Use genopick
directly instead.
"""

import importlib
import pkgutil
import sys
import warnings

import genopick

__version__ = "0.2.1"

warnings.warn(
    "gsbench has been renamed to genopick and will receive no further updates. "
    "Install genopick and replace 'gsbench' with 'genopick' in your imports and commands.",
    FutureWarning,  # shown to end users by default, unlike DeprecationWarning
    stacklevel=2,
)

# Alias every genopick submodule under the gsbench name, so old imports such
# as "from gsbench.models import GBLUP" keep working. gsbench.cli is a real
# module (see cli.py) so that "python -m gsbench.cli" still runs.
for _info in pkgutil.walk_packages(genopick.__path__, prefix="genopick."):
    if _info.name == "genopick.cli":
        continue
    _module = importlib.import_module(_info.name)
    _alias = "gsbench" + _info.name[len("genopick") :]
    sys.modules[_alias] = _module
    if _alias.count(".") == 1:
        globals()[_alias.split(".")[1]] = _module

del _info, _module, _alias
