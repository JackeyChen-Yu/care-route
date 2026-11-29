from copy import deepcopy
import json

import pytest

from care_route.data_validation import normalize_query, read_bundle, validate_bundle, validate_dataset


def check(dataset, **kwargs):
    return validate_dataset(**dataset, fixture_mode=True, **kwargs)


def test_fixture_mode_explicit_and_never_official(dataset):
    fixture = check(dataset)
    assert fixture.valid, fixture.errors
    assert fixture.mode == "synthetic_fixture"
    assert fixture.review_status == "PENDING_HUMAN_REVIEW"
    assert fixture.official_evaluation_ready is False
    assert fixture.counts == dict(tools=4, dev=4, test=4, groups=2, dev_unsupported=1, test_supported=3, test_unsupported=1)
    strict = validate_dataset(**dataset)
    assert not strict.valid
    for message in ("tools: expected exactly 40", "dev: expected exactly 40", "test: expected exactly 120", "test_unsupported: expected exactly 20", "groups: expected at least 6"):
        assert any(message in error for error in strict.errors)


def test_official_count_contract_without_review_claims(count_contract_data):
    report = validate_dataset(**count_contract_data, near_duplicate_threshold=None)
    assert report.valid, report.errors
    assert report.counts["test_supported"] == 100
    assert report.review_status == "PENDING_HUMAN_REVIEW"
    assert not report.official_evaluation_ready


@pytest.mark.parametrize("collection,expected", [("tools", 40), ("dev", 40), ("test", 120), ("groups", 6)])
def test_wrong_official_counts(count_contract_data, collection, expected):
    count_contract_data[collection].pop()
    report = validate_dataset(**count_contract_data, near_duplicate_threshold=None)
    assert not report.valid
    assert any(f"{collection}: expected" in error and str(expected) in error for error in report.errors)


def test_wrong_unsupported_count(count_contract_data):
    count_contract_data["test"][0].update(gold_tool_id="fake_tool_0", is_supported=True, gold_category="category_0", difficulty="easy")
    report = validate_dataset(**count_contract_data, near_duplicate_threshold=None)
    assert any("test_unsupported: expected exactly 20, got 19" in error for error in report.errors)


@pytest.mark.parametrize("collection", ["tools", "dev", "test", "groups"])
def test_duplicate_ids(dataset, collection):
    dataset[collection].append(deepcopy(dataset[collection][0]))
    report = check(dataset)
    assert any(f"{collection}: duplicate ID" in error for error in report.errors)


@pytest.mark.parametrize("collection", ["tools", "dev", "test", "groups"])
@pytest.mark.parametrize("value", [None, {}, "array", [42], []])
def test_malformed_or_empty_collections(dataset, collection, value):
    dataset[collection] = value
    assert not check(dataset).valid


@pytest.mark.parametrize("patch,fragment", [
    ({"gold_tool_id": "missing_tool"}, "unknown gold_tool_id"),
    ({"gold_category": "wrong"}, "gold_category"),
    ({"gold_category": " "}, "gold_category"),
    ({"gold_tool_id": None}, "requires one tool ID"),
    ({"gold_tool_id": ["order_status"]}, "gold_tool_id"),
    ({"single_intent": False}, "multi-intent"),
    ({"ambiguity_note": "Could also require tracking"}, "unresolved ambiguity_note"),
    ({"query": "   "}, "nonempty"),
    ({"query": "?!"}, "letters or numbers"),
])
def test_labels_and_ambiguity(dataset, patch, fragment):
    dataset["dev"][0].update(patch)
    report = check(dataset)
    assert not report.valid
    assert any(fragment in error for error in report.errors), report.errors


def test_optional_category_and_missing_review_metadata_warn(dataset):
    dataset["dev"][0].pop("gold_category")
    dataset["dev"][0].pop("single_intent")
    dataset["dev"][0].pop("provenance")
    dataset["dev"][0]["difficulty"] = "custom"
    report = check(dataset)
    assert report.valid, report.errors
    for fragment in ("single-intent", "provenance absent", "nonstandard difficulty"):
        assert any(fragment in warning for warning in report.warnings)


@pytest.mark.parametrize("patch", [
    {"gold_tool_id": "order_status"}, {"gold_category": "orders"},
    {"gold_tool_id": "NONE"}, {"is_supported": True},
])
def test_unsupported_semantics(dataset, patch):
    dataset["test"][-1].update(patch)
    assert not check(dataset).valid


@pytest.mark.parametrize("members,fragment", [
    (["order_status"], "two distinct IDs"),
    (["order_status", "order_status"], "two distinct IDs"),
    (["order_status", "missing"], "unknown tool ID"),
    (["order_status", "NONE"], "NONE is reserved"),
    ("order_status", "array"),
])
def test_group_membership(dataset, members, fragment):
    dataset["groups"][0]["tool_ids"] = members
    report = check(dataset)
    assert any(fragment in error for error in report.errors), report.errors


def test_duplicate_member_sets_are_not_additional_groups(dataset):
    dataset["groups"].append({"id": "same_pair", "tool_ids": list(reversed(dataset["groups"][0]["tool_ids"]))})
    assert any("duplicates membership" in error for error in check(dataset).errors)


def test_overlap_requires_documentation_on_all_involved_groups(dataset):
    dataset["groups"].append({"id": "cross_pair", "tool_ids": ["order_status", "request_refund"]})
    assert any("requires overlap_notes" in error for error in check(dataset).errors)
    for group in dataset["groups"]:
        group["overlap_notes"] = "UNIT TEST: deliberate overlap across fulfillment and refund intentions."
    report = check(dataset)
    assert report.valid, report.errors


def test_cross_split_ids_and_normalized_text_are_errors(dataset):
    dataset["test"][0]["id"] = dataset["dev"][0]["id"]
    dataset["test"][0]["query"] = dataset["dev"][0]["query"].upper().replace("?", "!!!")
    report = check(dataset)
    assert any("overlapping query ID" in error for error in report.errors)
    assert any("splits: normalized duplicate query text" in error for error in report.errors)


def test_within_split_duplicate_is_error(dataset):
    dataset["dev"][1]["query"] = dataset["dev"][0]["query"]
    assert any("dev: normalized duplicate" in error for error in check(dataset).errors)


def test_near_duplicate_is_warning_not_certification(dataset):
    dataset["dev"][0]["query"] = "Tell me where the carrier has delivered my shipped package today"
    dataset["test"][0]["query"] = "Tell me where the carrier has delivered my shipped package today please"
    report = check(dataset)
    assert report.valid, report.errors
    assert any("near-duplicate" in warning for warning in report.warnings)
    assert not any("near-duplicate" in warning for warning in check(dataset, near_duplicate_threshold=None).warnings)


def test_normalization_unicode_punctuation_whitespace():
    assert normalize_query("  ＰＡＣＫＡＧＥ—Status?!\n") == "package status"


def test_no_unsupported_dev_warns(dataset):
    dataset["dev"].pop()
    assert any("include a few unsupported" in warning for warning in check(dataset).warnings)


def test_human_review_flag_cannot_authorize_evaluation(dataset):
    for split in ("dev", "test"):
        for query in dataset[split]:
            query["human_reviewed"] = True
    report = check(dataset)
    assert not report.official_evaluation_ready
    assert report.review_status == "PENDING_HUMAN_REVIEW"


def test_validation_does_not_mutate_input(dataset):
    before = deepcopy(dataset)
    first = check(dataset).to_dict()
    assert check(dataset).to_dict() == first
    assert dataset == before


@pytest.mark.parametrize("content", ['{', '{"x": 1, "x": 2}', '[NaN]', '[Infinity]', '[]'])
def test_malformed_bundle(tmp_path, content):
    path = tmp_path / "bundle.json"
    path.write_text(content)
    with pytest.raises(ValueError):
        read_bundle(path)


def test_bundle_fixture_uses_the_same_structural_validation(fixture_file, dataset):
    bundle, digest = read_bundle(fixture_file)
    assert len(digest) == 64
    assert validate_bundle(bundle, fixture_mode=True).to_dict() == check(dataset).to_dict()
