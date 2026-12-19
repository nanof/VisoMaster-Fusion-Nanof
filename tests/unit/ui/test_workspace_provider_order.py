"""Workspace load applies the saved provider before anything loads a model."""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def test_saved_provider_is_applied_before_media_and_faces_load():
    source = (ROOT / "app/ui/widgets/actions/save_load_actions.py").read_text(
        encoding="utf-8"
    )
    func = next(
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name == "load_saved_workspace"
    )
    lines = {
        node.func.attr: node.lineno
        for node in ast.walk(func)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    applied = lines["apply_saved_execution_provider"]
    assert applied < lines["TargetMediaLoaderWorker"]
    assert applied < lines["InputFacesLoaderWorker"]


def test_every_theme_file_is_valid_utf8():
    for path in (ROOT / "app/ui/styles").glob("*.qss"):
        path.read_text(encoding="utf-8")
