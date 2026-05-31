import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from ingestion.ingestion import detect_schema_changes


def test_feature_added():
    prev = ["feature_0", "feature_1", "label"]
    curr = ["feature_0", "feature_1", "feature_2", "label"]
    added, removed = detect_schema_changes(prev, curr)
    assert "feature_2" in added
    assert removed == []


def test_feature_removed():
    prev = ["feature_0", "feature_1", "label"]
    curr = ["feature_0", "label"]
    added, removed = detect_schema_changes(prev, curr)
    assert added == []
    assert "feature_1" in removed


def test_no_change():
    schema = ["feature_0", "feature_1", "label"]
    added, removed = detect_schema_changes(schema, schema)
    assert added == []
    assert removed == []


def test_first_batch_no_changes():
    added, removed = detect_schema_changes(None, ["feature_0", "label"])
    assert added == []
    assert removed == []
