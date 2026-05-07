"""Tests for time semantics tracking."""

import pytest

from nl2sql.time_semantics import (
    TimeType,
    TimeGranularity,
    TimeSemantics,
    infer_time_semantics,
    validate_time_join,
    validate_time_filter,
)


class TestTimeType:
    def test_timeless(self):
        assert TimeType.TIMELESS is not None
    
    def test_event_time(self):
        assert TimeType.EVENT_TIME is not None
    
    def test_snapshot_time(self):
        assert TimeType.SNAPSHOT_TIME is not None
    
    def test_window_time(self):
        assert TimeType.WINDOW_TIME is not None


class TestTimeGranularity:
    def test_timestamp(self):
        assert TimeGranularity.TIMESTAMP is not None
    
    def test_date(self):
        assert TimeGranularity.DATE is not None
    
    def test_week(self):
        assert TimeGranularity.WEEK is not None
    
    def test_month(self):
        assert TimeGranularity.MONTH is not None
    
    def test_quarter(self):
        assert TimeGranularity.QUARTER is not None
    
    def test_year(self):
        assert TimeGranularity.YEAR is not None
    
    def test_is_coarser_than(self):
        assert TimeGranularity.YEAR.is_coarser_than(TimeGranularity.MONTH)
        assert TimeGranularity.MONTH.is_coarser_than(TimeGranularity.DATE)
        assert TimeGranularity.DATE.is_coarser_than(TimeGranularity.TIMESTAMP)
        assert not TimeGranularity.TIMESTAMP.is_coarser_than(TimeGranularity.DATE)


class TestTimeSemantics:
    def test_timeless(self):
        ts = TimeSemantics.timeless()
        assert ts.time_type == TimeType.TIMELESS
        assert ts.time_column is None
        assert ts.granularity is None
    
    def test_event_time(self):
        ts = TimeSemantics.event("order_date", TimeGranularity.DATE)
        assert ts.time_type == TimeType.EVENT_TIME
        assert ts.time_column == "order_date"
        assert ts.granularity == TimeGranularity.DATE
        assert not ts.is_aligned
    
    def test_event_time_with_timezone(self):
        ts = TimeSemantics.event("created_at", TimeGranularity.TIMESTAMP, time_zone="UTC")
        assert ts.time_zone == "UTC"
    
    def test_snapshot_time(self):
        ts = TimeSemantics.snapshot("snapshot_date", TimeGranularity.DATE)
        assert ts.time_type == TimeType.SNAPSHOT_TIME
        assert ts.time_column == "snapshot_date"
    
    def test_window_time(self):
        ts = TimeSemantics.window("month", TimeGranularity.MONTH)
        assert ts.time_type == TimeType.WINDOW_TIME
        assert ts.is_aligned  # Window times are typically aligned
    
    def test_frozen(self):
        ts = TimeSemantics.timeless()
        with pytest.raises(AttributeError):
            ts.time_type = TimeType.EVENT_TIME


class TestInferTimeSemantics:
    def test_infer_date_column(self):
        # Function takes a list of columns
        info = infer_time_semantics(["date"])
        assert info is not None
        assert info.granularity == TimeGranularity.DATE
    
    def test_infer_timestamp_column(self):
        info = infer_time_semantics(["created_at"])
        assert info is not None
        assert info.granularity == TimeGranularity.TIMESTAMP
    
    def test_infer_year_column(self):
        info = infer_time_semantics(["year"])
        assert info is not None
        assert info.granularity == TimeGranularity.YEAR
    
    def test_non_time_column(self):
        info = infer_time_semantics(["customer_name"])
        # Should return timeless for non-time columns
        assert info.time_type == TimeType.TIMELESS
    
    def test_window_time_with_group_by(self):
        info = infer_time_semantics(["month", "revenue"], group_by=["month"])
        assert info.time_type == TimeType.WINDOW_TIME
        assert info.granularity == TimeGranularity.MONTH


class TestTimeJoinValidation:
    def test_same_granularity_valid(self):
        ts1 = TimeSemantics.event("date1", TimeGranularity.DATE)
        ts2 = TimeSemantics.event("date2", TimeGranularity.DATE)
        result = validate_time_join(ts1, ts2)
        assert result.valid
    
    def test_timeless_valid_with_anything(self):
        timeless = TimeSemantics.timeless()
        event = TimeSemantics.event("date", TimeGranularity.DATE)
        result = validate_time_join(timeless, event)
        assert result.valid
    
    def test_both_timeless_valid(self):
        ts1 = TimeSemantics.timeless()
        ts2 = TimeSemantics.timeless()
        result = validate_time_join(ts1, ts2)
        assert result.valid


class TestTimeFilterValidation:
    def test_basic_filter(self):
        ts = TimeSemantics.event("order_date", TimeGranularity.DATE)
        result = validate_time_filter(ts, ">=", "2024-01-01")
        assert result.valid
