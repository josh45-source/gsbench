# gsbench has moved to genopick

**gsbench has been renamed to [genopick](https://pypi.org/project/genopick/).**
This is the final release of `gsbench`. It contains no code of its own: it
installs genopick and re-exports it, with a deprecation warning. It will not
be updated again.

Switch to genopick:

```bash
pip uninstall gsbench
pip install genopick          # or: pip install "genopick[full]"
```

| Before | After |
|---|---|
| `pip install gsbench` | `pip install genopick` |
| `gsbench run ...` | `genopick run ...` |
| `import gsbench` / `from gsbench.models import GBLUP` | `import genopick` / `from genopick.models import GBLUP` |
| `gsbench_output/` (default output folder) | `genopick_output/` |

Until you switch, `import gsbench` and the `gsbench` command keep working:
both print a deprecation warning and run genopick.

Source, documentation and issues: <https://github.com/josh45-source/genopick>
