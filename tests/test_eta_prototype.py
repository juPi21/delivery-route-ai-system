"""Автоматизовані тести (pytest) для прототипу компонента ШІ."""

import numpy as np
import pytest

from src.eta_prototype import (
    DEFAULT_TEST_CASES,
    ai_predict_eta,
    evaluate_decision_rules,
    run_evaluation,
    train_eta_model,
)


@pytest.fixture(scope="module")
def trained_model():
    model, _ = train_eta_model()
    return model


def test_model_training_and_valid_predictions(trained_model):
    report = run_evaluation(model=trained_model, test_cases=DEFAULT_TEST_CASES)
    metrics = report["metrics"]

    assert metrics["valid_count"] == 5
    assert metrics["within_threshold_count"] == 5
    assert metrics["accuracy_pct"] == 100.0
    assert metrics["mae_sec"] == pytest.approx(68.8, abs=0.5)
    assert metrics["mape_pct"] == pytest.approx(5.43, abs=0.1)


@pytest.mark.parametrize(
    "kwargs,expected_reason",
    [
        (
            {"distance_km": 0, "traffic_status": "low", "weather_condition": "clear", "is_rush_hour": 0, "goods_weight_kg": 2.0},
            "Відстань повинна бути більшою за 0",
        ),
        (
            {"distance_km": 5.0, "traffic_status": "unknown", "weather_condition": "rain", "is_rush_hour": 0, "goods_weight_kg": 3.0},
            "Невідомий рівень завантаженості дороги",
        ),
        (
            {"distance_km": 5.0, "traffic_status": "low", "weather_condition": "unknown", "is_rush_hour": 0, "goods_weight_kg": 3.0},
            "Невідомі погодні умови",
        ),
        (
            {"distance_km": 5.0, "traffic_status": "low", "weather_condition": "clear", "is_rush_hour": 2, "goods_weight_kg": 3.0},
            "Година пік повинна мати значення 0 або 1",
        ),
        (
            {"distance_km": 5.0, "traffic_status": "low", "weather_condition": "clear", "is_rush_hour": 0, "goods_weight_kg": -4.0},
            "Вага вантажу повинна бути більшою за 0",
        ),
        (
            {"distance_km": np.nan, "traffic_status": "low", "weather_condition": "clear", "is_rush_hour": 0, "goods_weight_kg": 2.0},
            "Некоректні числові значення",
        ),
        (
            {"distance_km": 5.0, "traffic_status": "low", "weather_condition": "clear", "is_rush_hour": 0, "goods_weight_kg": "невідомо"},
            "Відстань і вага повинні бути числами",
        ),
    ],
)
def test_invalid_inputs_return_fallback(trained_model, kwargs, expected_reason):
    result = ai_predict_eta(**kwargs, model=trained_model)
    assert result["status"] == "fallback"
    assert result["reason"] == expected_reason


def test_boolean_rush_hour_is_rejected_as_invalid(trained_model):
    result = ai_predict_eta(
        distance_km=5.0,
        traffic_status="low",
        weather_condition="clear",
        is_rush_hour=True,
        goods_weight_kg=3.0,
        model=trained_model,
    )
    assert result["status"] == "fallback"


def test_decision_rules_thresholds():
    high_conf_high_delay = evaluate_decision_rules(
        predicted_sec=2686,
        confidence=0.83,
        distance_km=12.0,
        goods_weight_kg=16.0,
    )
    assert high_conf_high_delay["decision"] == "automatic"
    assert high_conf_high_delay["trigger_dp03_reroute"] is True
    assert high_conf_high_delay["trigger_dp05_sms"] is True

    med_conf_low_delay = evaluate_decision_rules(
        predicted_sec=371,
        confidence=0.78,
        distance_km=3.0,
        goods_weight_kg=2.0,
    )
    assert med_conf_low_delay["decision"] == "human_review"
    assert med_conf_low_delay["trigger_dp03_reroute"] is False
    assert med_conf_low_delay["trigger_dp05_sms"] is False

    low_conf = evaluate_decision_rules(
        predicted_sec=1000,
        confidence=0.45,
        distance_km=5.0,
        goods_weight_kg=4.0,
    )
    assert low_conf["decision"] == "rejected"
