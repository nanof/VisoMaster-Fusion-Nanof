"""Import app modules against stubbed dependencies without leaking the stubs."""

from __future__ import annotations

import importlib
import sys
from contextlib import contextmanager
from types import ModuleType
from typing import Iterable, Iterator
from unittest.mock import MagicMock

QT_MODULES = (
    "PySide6",
    "PySide6.QtWidgets",
    "PySide6.QtCore",
    "PySide6.QtGui",
)
_MISSING = object()


def stub_module(name: str) -> MagicMock:
    module = MagicMock()
    module.__name__ = name
    module.__spec__ = None
    return module


def _set_package_attr(name: str, module: object) -> None:
    """``from package import name`` prefers this attribute to ``sys.modules``."""
    parent_name, _, attr = name.rpartition(".")
    parent = sys.modules.get(parent_name)
    if not isinstance(parent, ModuleType):
        return
    if module is not _MISSING:
        setattr(parent, attr, module)
    elif attr in vars(parent):
        delattr(parent, attr)


@contextmanager
def stubbed_modules(names: Iterable[str], fresh: Iterable[str] = ()) -> Iterator[None]:
    """Replace *names* with stubs, and import *fresh* again, inside the block.

    On exit ``sys.modules`` is as before, and the ``app`` modules that were first
    imported inside are forgotten because they may hold a stub. A test file keeps
    using the objects that it imported in the block.
    """
    names, fresh = list(names), list(fresh)
    # ``import a.b.c`` does not import ``a.b`` when a stub of ``a.b.c`` is there.
    for name in names:
        if name.startswith("app."):
            importlib.import_module(name.rpartition(".")[0])
    before = dict(sys.modules)
    try:
        for name in names:
            sys.modules[name] = stub_module(name)
            _set_package_attr(name, sys.modules[name])
        for name in fresh:
            sys.modules.pop(name, None)
            _set_package_attr(name, _MISSING)
        yield
    finally:
        imported = [
            name
            for name in sys.modules
            if name not in before and name.partition(".")[0] == "app"
        ]
        for name in {*names, *fresh, *imported}:
            _set_package_attr(name, before.get(name, _MISSING))
            if name in before:
                sys.modules[name] = before[name]
            else:
                sys.modules.pop(name, None)
