"""Regression tests for reviewer-driven escalation revisions."""
import pytest

from modules.confidence import normalise_error, escalation_score
from modules import policy_engine
from modules.policy_engine import _isolated


def test_prediction_error_uses_mbps_scale():
    assert normalise_error(60.0, 50.0, max_val=100.0) == pytest.approx(0.1)


def test_prediction_error_rejects_non_positive_scale():
    with pytest.raises(ValueError):
        normalise_error(60.0, 50.0, max_val=0.0)


def test_escalation_weights_must_sum_to_one():
    with pytest.raises(ValueError):
        escalation_score(0.1, 0.2, 0.3, w_e=0.5, w_a=0.3, w_q=0.3)


def test_anomaly_containment_does_not_automatically_call_llm():
    _isolated.clear()
    result = policy_engine.evaluate(
        device_id="test-anomaly",
        device_type="ICU Monitoring",
        priority=8,
        bandwidth=20.0,
        latency=2.0,
        predicted_bw=21.0,
        anomaly_score=0.9,
        esc_score=0.5,
        congested=False,
        total_usage=50.0,
    )
    assert result["action"] == "ISOLATE_DEVICE"
    assert result["invoke_llm"] is False
    assert result["decision_path"] == "local_policy"
    _isolated.clear()


def test_llm_requires_high_fused_score_and_congestion():
    result = policy_engine.evaluate(
        device_id="test-high-risk",
        device_type="ICU Monitoring",
        priority=8,
        bandwidth=20.0,
        latency=2.0,
        predicted_bw=21.0,
        anomaly_score=0.1,
        esc_score=0.95,
        congested=True,
        total_usage=190.0,
    )
    assert result["invoke_llm"] is True
    assert result["decision_path"] == "selective_llm"


def test_emergency_uses_deterministic_fast_path():
    _isolated.clear()
    result = policy_engine.evaluate(
        device_id="test-emergency",
        device_type="Emergency Ambulance",
        priority=10,
        bandwidth=50.0,
        latency=2.0,
        predicted_bw=60.0,
        anomaly_score=0.9,
        esc_score=1.0,
        congested=True,
        total_usage=195.0,
        emergency=True,
    )
    assert result["action"] == "EMERGENCY_FAST_PATH"
    assert result["invoke_llm"] is False
    assert result["allocation"]["priority"] == "Critical"
    assert result["decision_path"] == "emergency_fast_path"
