"""The start-up cleanup of the Triton cache must only drop old version folders."""

from custom_kernels.triton_ops import _prune_old_triton_cache


def test_prune_keeps_the_entries_that_triton_reuses(tmp_path):
    current = "3.6.0_130_py312"
    old = "3.4.0_129_py311"
    entry = "2A45N2UXGBNIRQEMW5AZRW2NJSTPPDJ3AVZHUJO562PXBHF3VLSA"
    for folder in (entry, "my_backup", f"{current}/{entry}", f"{old}/{entry}"):
        (tmp_path / folder).mkdir(parents=True)
        (tmp_path / folder / "kernel.cubin").write_bytes(b"x")

    _prune_old_triton_cache(tmp_path, current)

    assert {child.name for child in tmp_path.iterdir()} == {entry, "my_backup", current}
    assert (tmp_path / entry / "kernel.cubin").exists()
    assert (tmp_path / current / entry / "kernel.cubin").exists()
