"""Regenerate the state machine diagram.  python docs/draw.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from matching_agent import build_graph  # noqa: E402

out = Path(__file__).parent
(out / "state_machine_generated.mmd").write_text(build_graph().get_graph().draw_mermaid())
