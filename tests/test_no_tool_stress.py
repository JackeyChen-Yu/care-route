import json
from collections import Counter, defaultdict
from pathlib import Path

from care_route.data_validation import normalize_query, validate_bundle


DATA = Path(__file__).parents[1] / "data" / "benchmark_v1.json"


def test_combined_bundle_preserves_pair_labels():
    bundle = json.loads(DATA.read_bytes())
    pairs = defaultdict(list)
    for row in bundle["queries"]:
        if row.get("pair_id"):
            pairs[row["pair_id"]].append(row)
    assert len(pairs) == 24
    assert Counter(rows[0]["axis"] for rows in pairs.values()) == {
        "lifecycle": 6, "operation": 6, "entity": 6, "scope": 6,
    }
    for rows in pairs.values():
        positive, negative = sorted(rows, key=lambda row: not row["is_supported"])
        assert positive["gold_tool_id"] == positive["near_miss_tool"] == negative["near_miss_tool"]
        assert negative["gold_tool_id"] is None and negative["gold_category"] is None
        assert normalize_query(positive["query"]) != normalize_query(negative["query"])


def test_bundle_rejects_a_development_query_reused_in_test():
    bundle = json.loads(DATA.read_bytes())
    bundle["queries"][0]["query"] = bundle["dev"][0]["query"]
    assert any("normalized duplicate query text" in error for error in validate_bundle(bundle).errors)
