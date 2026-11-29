"""All data here is synthetic unit-test input, never an experimental dataset."""

from copy import deepcopy
import json

import pytest


SYNTHETIC_DATA = {'tools': [{'id': 'order_status',
            'name': 'Order Status',
            'category': 'orders',
            'description': 'Read fulfillment status of an existing store order.',
            'parameters': {'order_id': {'type': 'string', 'required': True}},
            'applicable_when': ['Customer asks whether an order is being processed'],
            'not_applicable_when': ['Customer asks for the carrier location of a shipped package']},
           {'id': 'track_shipping',
            'name': 'Track Shipping',
            'category': 'logistics',
            'description': 'Read carrier progress and location of a shipped package.',
            'parameters': {'tracking_id': {'type': 'string', 'required': True}},
            'applicable_when': ['Customer asks where a shipped package is'],
            'not_applicable_when': ['Customer asks whether an unshipped order is being processed']},
           {'id': 'request_refund',
            'name': 'Request Refund',
            'category': 'refunds',
            'description': 'Submit a new refund request for a purchased item.',
            'applicable_when': ['Customer wants to start a refund'],
            'not_applicable_when': ['Customer wants progress of an already submitted refund']},
           {'id': 'refund_status',
            'name': 'Refund Status',
            'category': 'refunds',
            'description': 'Read processing status of an already submitted refund.',
            'applicable_when': ['Customer asks about an existing refund'],
            'not_applicable_when': ['Customer wants to create a new refund request']}],
 'groups': [{'id': 'order_vs_shipping', 'tool_ids': ['order_status', 'track_shipping']},
            {'id': 'refund_request_vs_status', 'tool_ids': ['request_refund', 'refund_status']}],
 'dev': [{'id': 'fixture_dev_01',
          'query': 'Has the store begun processing order A17?',
          'gold_tool_id': 'order_status',
          'is_supported': True,
          'difficulty': 'confusable',
          'gold_category': 'orders',
          'single_intent': True,
          'provenance': 'Handwritten synthetic unit-test fixture; not benchmark data'},
         {'id': 'fixture_dev_02',
          'query': "Show the carrier's latest location for parcel TR42.",
          'gold_tool_id': 'track_shipping',
          'is_supported': True,
          'difficulty': 'confusable',
          'gold_category': 'logistics',
          'single_intent': True,
          'provenance': 'Handwritten synthetic unit-test fixture; not benchmark data'},
         {'id': 'fixture_dev_03',
          'query': 'I want to submit a new refund for the broken mug.',
          'gold_tool_id': 'request_refund',
          'is_supported': True,
          'difficulty': 'confusable',
          'gold_category': 'refunds',
          'single_intent': True,
          'provenance': 'Handwritten synthetic unit-test fixture; not benchmark data'},
         {'id': 'fixture_dev_04',
          'query': 'Please book a flight to Tokyo for me.',
          'gold_tool_id': None,
          'is_supported': False,
          'difficulty': 'unsupported',
          'gold_category': None,
          'single_intent': True,
          'provenance': 'Handwritten synthetic unit-test fixture; not benchmark data'}],
 'test': [{'id': 'fixture_test_01',
           'query': 'Is the refund I filed last Tuesday approved yet?',
           'gold_tool_id': 'refund_status',
           'is_supported': True,
           'difficulty': 'confusable',
           'gold_category': 'refunds',
           'single_intent': True,
           'provenance': 'Handwritten synthetic unit-test fixture; not benchmark data'},
          {'id': 'fixture_test_02',
           'query': 'The courier collected my box; which depot is it at?',
           'gold_tool_id': 'track_shipping',
           'is_supported': True,
           'difficulty': 'confusable',
           'gold_category': 'logistics',
           'single_intent': True,
           'provenance': 'Handwritten synthetic unit-test fixture; not benchmark data'},
          {'id': 'fixture_test_03',
           'query': 'Start a reimbursement request for the faulty headphones.',
           'gold_tool_id': 'request_refund',
           'is_supported': True,
           'difficulty': 'confusable',
           'gold_category': 'refunds',
           'single_intent': True,
           'provenance': 'Handwritten synthetic unit-test fixture; not benchmark data'},
          {'id': 'fixture_test_04',
           'query': "Can you diagnose my laptop's hardware failure?",
           'gold_tool_id': None,
           'is_supported': False,
           'difficulty': 'unsupported',
           'gold_category': None,
           'single_intent': True,
           'provenance': 'Handwritten synthetic unit-test fixture; not benchmark data'}]}


@pytest.fixture
def dataset():
    return deepcopy(SYNTHETIC_DATA)


@pytest.fixture
def fixture_file(tmp_path, dataset):
    path = tmp_path / "fixture.json"
    path.write_text(json.dumps({**dataset, "queries": dataset["test"]}), encoding="utf-8")
    return path


@pytest.fixture
def count_contract_data():
    """Mechanical in-memory boundary test ONLY; no semantic gold-label claims."""
    tools = [
        {"id": f"fake_tool_{i}", "name": f"Fake tool {i}", "category": f"category_{i % 4}",
         "description": "Synthetic count-boundary record; not a real tool."}
        for i in range(40)
    ]

    def queries(split, count, unsupported):
        rows = []
        for i in range(count):
            supported = i >= unsupported
            tool = tools[i % 40]
            rows.append({
                "id": f"fake_{split}_{i}", "query": f"Synthetic {split} count check number {i}",
                "gold_tool_id": tool["id"] if supported else None,
                "is_supported": supported,
                "gold_category": tool["category"] if supported else None,
                "difficulty": "easy" if supported else "unsupported",
                "single_intent": True, "provenance": "UNIT TEST ONLY: mechanically generated",
            })
        return rows

    return {
        "tools": tools, "dev": queries("dev", 40, 3), "test": queries("test", 120, 20),
        "groups": [{"id": f"fake_group_{i}", "tool_ids": [f"fake_tool_{2*i}", f"fake_tool_{2*i+1}"]} for i in range(6)],
    }
