from pathlib import Path

from mbi.backends.fake import FakeBackend
from mbi.metrics import compare_to_reference
from mbi.plot import write_plots
from mbi.prompts import build_prompts
from mbi.runner import sweep
from mbi.types import Sampling


def test_plots_are_pngs(tmp_path: Path) -> None:
    records = sweep(
        FakeBackend(diverge_at=1),
        build_prompts(3),
        batch_sizes=(1, 4),
        slot_spec="0",
        sampling=Sampling(max_tokens=3),
        limit=2,
    )
    paths = write_plots(tmp_path, compare_to_reference(records))
    assert len(paths) == 3
    for path in paths:
        assert path.read_bytes().startswith(b"\x89PNG")
