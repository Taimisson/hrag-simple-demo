"""Testes minimos da fusao RRF."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hrag.retrieval import reciprocal_rank_fusion  # noqa: E402


def test_rrf_rewards_items_in_multiple_rankings():
    # 'a' aparece em ambos os rankings -> deve ficar acima de 'c' e 'd'
    fused = reciprocal_rank_fusion(
        [["a", "b", "c"], ["b", "a", "d"]], k=60
    )
    assert fused["a"] > fused["c"]
    assert fused["b"] > fused["d"]


def test_rrf_top_item_is_in_both_lists():
    fused = reciprocal_rank_fusion(
        [["x", "y", "z"], ["y", "x"]], k=60
    )
    top = max(fused.items(), key=lambda kv: kv[1])[0]
    assert top in {"x", "y"}
