"""Bundle local codecs and manager discovery for the same SSH process."""

from pathlib import Path


def payload(modules, entry):
    sources = {m.__name__.split(".")[-1]: Path(m.__file__).read_text() for m in modules}
    return (
        f"SOURCES = {sources!r}\n"
        + """import json, sys, types
package = types.ModuleType("qwen_r9700_lab")
package.__path__ = []
sys.modules[package.__name__] = package
for name, text in SOURCES.items():
    module = types.ModuleType(package.__name__ + "." + name)
    module.__package__ = package.__name__
    sys.modules[module.__name__] = module
    setattr(package, name, module)
    exec(compile(text, name + ".py", "exec"), vars(module))
"""
        + entry
    )
