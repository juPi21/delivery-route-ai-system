"""Прототип компонента штучного інтелекту для прогнозування часу доставки (ETA)."""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error

TRAFFIC_MAP: Dict[str, int] = {
    "low": 1,
    "medium": 2,
    "high": 3,
}

WEATHER_MAP: Dict[str, int] = {
    "clear": 1,
    "rain": 2,
    "snow": 3,
}

FEATURE_COLUMNS: List[str] = [
    "distance_km",
    "traffic_num",
    "weather_num",
    "is_rush_hour",
    "goods_weight_kg",
]

DEFAULT_TRAIN_RECORDS: List[Dict[str, Any]] = [
    {"order_id": "ord-8801", "distance_km": 3.5, "traffic_status": "low", "weather_condition": "clear", "is_rush_hour": 0, "goods_weight_kg": 2.5, "travel_time_sec": 375},
    {"order_id": "ord-8802", "distance_km": 8.0, "traffic_status": "medium", "weather_condition": "clear", "is_rush_hour": 0, "goods_weight_kg": 12.0, "travel_time_sec": 1032},
    {"order_id": "ord-8803", "distance_km": 12.5, "traffic_status": "high", "weather_condition": "rain", "is_rush_hour": 1, "goods_weight_kg": 18.5, "travel_time_sec": 2873},
    {"order_id": "ord-8804", "distance_km": 5.0, "traffic_status": "low", "weather_condition": "clear", "is_rush_hour": 0, "goods_weight_kg": 4.0, "travel_time_sec": 510},
    {"order_id": "ord-8805", "distance_km": 15.0, "traffic_status": "high", "weather_condition": "snow", "is_rush_hour": 1, "goods_weight_kg": 25.0, "travel_time_sec": 3851},
    {"order_id": "ord-8806", "distance_km": 2.0, "traffic_status": "low", "weather_condition": "clear", "is_rush_hour": 0, "goods_weight_kg": 1.2, "travel_time_sec": 240},
    {"order_id": "ord-8807", "distance_km": 10.0, "traffic_status": "medium", "weather_condition": "rain", "is_rush_hour": 0, "goods_weight_kg": 8.0, "travel_time_sec": 1457},
    {"order_id": "ord-8808", "distance_km": 7.5, "traffic_status": "high", "weather_condition": "clear", "is_rush_hour": 1, "goods_weight_kg": 15.0, "travel_time_sec": 1608},
    {"order_id": "ord-8809", "distance_km": 14.0, "traffic_status": "high", "weather_condition": "snow", "is_rush_hour": 1, "goods_weight_kg": 22.0, "travel_time_sec": 3626},
    {"order_id": "ord-8810", "distance_km": 6.0, "traffic_status": "medium", "weather_condition": "clear", "is_rush_hour": 0, "goods_weight_kg": 5.5, "travel_time_sec": 789},
    {"order_id": "ord-8811", "distance_km": 4.5, "traffic_status": "low", "weather_condition": "rain", "is_rush_hour": 0, "goods_weight_kg": 3.0, "travel_time_sec": 525},
    {"order_id": "ord-8812", "distance_km": 11.0, "traffic_status": "high", "weather_condition": "clear", "is_rush_hour": 1, "goods_weight_kg": 14.0, "travel_time_sec": 2191},
    {"order_id": "ord-8813", "distance_km": 9.0, "traffic_status": "medium", "weather_condition": "snow", "is_rush_hour": 0, "goods_weight_kg": 19.0, "travel_time_sec": 1656},
    {"order_id": "ord-8814", "distance_km": 16.0, "traffic_status": "high", "weather_condition": "rain", "is_rush_hour": 1, "goods_weight_kg": 10.0, "travel_time_sec": 3423},
    {"order_id": "ord-8815", "distance_km": 3.0, "traffic_status": "low", "weather_condition": "clear", "is_rush_hour": 0, "goods_weight_kg": 1.5, "travel_time_sec": 330},
    {"order_id": "ord-8816", "distance_km": 13.0, "traffic_status": "medium", "weather_condition": "clear", "is_rush_hour": 0, "goods_weight_kg": 7.5, "travel_time_sec": 1639},
    {"order_id": "ord-8817", "distance_km": 8.5, "traffic_status": "high", "weather_condition": "rain", "is_rush_hour": 1, "goods_weight_kg": 16.0, "travel_time_sec": 2107},
    {"order_id": "ord-8818", "distance_km": 6.5, "traffic_status": "low", "weather_condition": "clear", "is_rush_hour": 0, "goods_weight_kg": 4.5, "travel_time_sec": 645},
    {"order_id": "ord-8819", "distance_km": 12.0, "traffic_status": "high", "weather_condition": "snow", "is_rush_hour": 1, "goods_weight_kg": 20.0, "travel_time_sec": 3177},
    {"order_id": "ord-8820", "distance_km": 5.5, "traffic_status": "medium", "weather_condition": "clear", "is_rush_hour": 0, "goods_weight_kg": 6.0, "travel_time_sec": 728},
    {"order_id": "ord-8821", "distance_km": 7.0, "traffic_status": "low", "weather_condition": "clear", "is_rush_hour": 0, "goods_weight_kg": 3.5, "travel_time_sec": 690},
    {"order_id": "ord-8822", "distance_km": 10.5, "traffic_status": "high", "weather_condition": "rain", "is_rush_hour": 1, "goods_weight_kg": 11.0, "travel_time_sec": 2370},
    {"order_id": "ord-8823", "distance_km": 4.0, "traffic_status": "medium", "weather_condition": "clear", "is_rush_hour": 0, "goods_weight_kg": 2.0, "travel_time_sec": 546},
    {"order_id": "ord-8824", "distance_km": 14.5, "traffic_status": "high", "weather_condition": "snow", "is_rush_hour": 1, "goods_weight_kg": 17.5, "travel_time_sec": 3738},
    {"order_id": "ord-8825", "distance_km": 9.5, "traffic_status": "low", "weather_condition": "rain", "is_rush_hour": 0, "goods_weight_kg": 9.0, "travel_time_sec": 1043},
]

DEFAULT_TEST_CASES: List[Dict[str, Any]] = [
    {"distance_km": 3.0, "traffic_status": "low", "weather_condition": "clear", "is_rush_hour": 0, "goods_weight_kg": 2.0, "expected_sec": 330},
    {"distance_km": 8.0, "traffic_status": "medium", "weather_condition": "rain", "is_rush_hour": 0, "goods_weight_kg": 10.0, "expected_sec": 1180},
    {"distance_km": 12.0, "traffic_status": "high", "weather_condition": "clear", "is_rush_hour": 1, "goods_weight_kg": 16.0, "expected_sec": 2480},
    {"distance_km": 14.0, "traffic_status": "high", "weather_condition": "snow", "is_rush_hour": 1, "goods_weight_kg": 20.0, "expected_sec": 3630},
    {"distance_km": 5.0, "traffic_status": "low", "weather_condition": "rain", "is_rush_hour": 0, "goods_weight_kg": 3.5, "expected_sec": 580},
    {"distance_km": 0, "traffic_status": "low", "weather_condition": "clear", "is_rush_hour": 0, "goods_weight_kg": 2.0, "expected_sec": None},
    {"distance_km": 5.0, "traffic_status": "unknown", "weather_condition": "rain", "is_rush_hour": 0, "goods_weight_kg": 3.0, "expected_sec": None},
    {"distance_km": 5.0, "traffic_status": "low", "weather_condition": "unknown", "is_rush_hour": 0, "goods_weight_kg": 3.0, "expected_sec": None},
    {"distance_km": 5.0, "traffic_status": "low", "weather_condition": "clear", "is_rush_hour": 2, "goods_weight_kg": 3.0, "expected_sec": None},
    {"distance_km": 5.0, "traffic_status": "low", "weather_condition": "clear", "is_rush_hour": 0, "goods_weight_kg": -4.0, "expected_sec": None},
    {"distance_km": np.nan, "traffic_status": "low", "weather_condition": "clear", "is_rush_hour": 0, "goods_weight_kg": 2.0, "expected_sec": None},
    {"distance_km": 5.0, "traffic_status": "low", "weather_condition": "clear", "is_rush_hour": 0, "goods_weight_kg": "невідомо", "expected_sec": None},
]


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Перетворює вхідні параметри доставки у числовий набір ознак."""
    prepared = df.copy()
    prepared["traffic_num"] = prepared["traffic_status"].map(TRAFFIC_MAP)
    prepared["weather_num"] = prepared["weather_condition"].map(WEATHER_MAP)
    return prepared[FEATURE_COLUMNS]


def train_eta_model(
    train_records: Optional[List[Dict[str, Any]]] = None,
    n_estimators: int = 100,
    random_state: int = 42,
) -> Tuple[RandomForestRegressor, pd.DataFrame]:
    """Навчає модель RandomForestRegressor на історичних даних поїздок."""
    records = train_records if train_records is not None else DEFAULT_TRAIN_RECORDS
    df_train = pd.DataFrame(records)
    model = RandomForestRegressor(n_estimators=n_estimators, random_state=random_state)
    model.fit(prepare_features(df_train), df_train["travel_time_sec"])
    return model, df_train


def validate_inputs(
    distance_km: Any,
    traffic_status: Any,
    weather_condition: Any,
    is_rush_hour: Any,
    goods_weight_kg: Any,
) -> Tuple[bool, Optional[str], Optional[Dict[str, Any]]]:
    """Перевіряє коректність вхідних параметрів перед викликом ML-моделі."""
    try:
        dist_val = float(distance_km)
        weight_val = float(goods_weight_kg)
    except (TypeError, ValueError):
        return False, "Відстань і вага повинні бути числами", None

    if not np.isfinite(dist_val) or not np.isfinite(weight_val):
        return False, "Некоректні числові значення", None

    if dist_val <= 0:
        return False, "Відстань повинна бути більшою за 0", None

    if weight_val <= 0:
        return False, "Вага вантажу повинна бути більшою за 0", None

    if traffic_status not in TRAFFIC_MAP:
        return False, "Невідомий рівень завантаженості дороги", None

    if weather_condition not in WEATHER_MAP:
        return False, "Невідомі погодні умови", None

    if (
        isinstance(is_rush_hour, (bool, np.bool_))
        or not isinstance(is_rush_hour, (int, np.integer, float, np.floating))
        or not np.isfinite(is_rush_hour)
        or is_rush_hour not in (0, 1)
    ):
        return False, "Година пік повинна мати значення 0 або 1", None

    normalized = {
        "distance_km": dist_val,
        "traffic_status": traffic_status,
        "weather_condition": weather_condition,
        "is_rush_hour": int(is_rush_hour),
        "goods_weight_kg": weight_val,
    }
    return True, None, normalized


def evaluate_decision_rules(
    predicted_sec: int,
    confidence: float,
    distance_km: float,
    goods_weight_kg: float,
) -> Dict[str, Any]:
    """Застосовує правила довіри (confidence) та порогові рішення DP-03 і DP-05."""
    if confidence >= 0.80:
        decision = "automatic"
    elif confidence >= 0.60:
        decision = "human_review"
    else:
        decision = "rejected"

    baseline_sec = int(distance_km * 90 + (180 if goods_weight_kg > 15 else 60))
    delay_min = round(max(0.0, (predicted_sec - baseline_sec) / 60), 1)

    return {
        "decision": decision,
        "baseline_travel_time_sec": baseline_sec,
        "estimated_delay_min": delay_min,
        "trigger_dp03_reroute": bool(delay_min >= 7.0),
        "trigger_dp05_sms": bool(delay_min >= 15.0),
    }


def ai_predict_eta(
    distance_km: Any,
    traffic_status: Any,
    weather_condition: Any,
    is_rush_hour: Any,
    goods_weight_kg: Any,
    model: Optional[RandomForestRegressor] = None,
) -> Dict[str, Any]:
    """Прогнозує час доставки та формує рішення для наступних компонентів."""
    is_valid, reason, normalized = validate_inputs(
        distance_km=distance_km,
        traffic_status=traffic_status,
        weather_condition=weather_condition,
        is_rush_hour=is_rush_hour,
        goods_weight_kg=goods_weight_kg,
    )
    if not is_valid or normalized is None:
        return {
            "status": "fallback",
            "reason": reason,
        }

    active_model = model if model is not None else train_eta_model()[0]
    row_df = pd.DataFrame([normalized])
    x_row = prepare_features(row_df)

    tree_preds = np.array(
        [float(tree.predict(x_row)[0]) for tree in active_model.estimators_],
        dtype=float,
    )
    predicted_sec = int(round(float(np.mean(tree_preds))))

    confidence = round(
        max(
            0.0,
            min(1.0, 1.0 - (float(np.std(tree_preds)) / max(predicted_sec, 1))),
        ),
        2,
    )

    rules_res = evaluate_decision_rules(
        predicted_sec=predicted_sec,
        confidence=confidence,
        distance_km=normalized["distance_km"],
        goods_weight_kg=normalized["goods_weight_kg"],
    )

    return {
        "status": "ok",
        "predicted_travel_time_sec": predicted_sec,
        "estimated_delay_min": rules_res["estimated_delay_min"],
        "confidence": confidence,
        "decision": rules_res["decision"],
        "trigger_dp03_reroute": rules_res["trigger_dp03_reroute"],
        "trigger_dp05_sms": rules_res["trigger_dp05_sms"],
    }


def run_evaluation(
    model: RandomForestRegressor,
    test_cases: Optional[List[Dict[str, Any]]] = None,
    error_threshold_pct: float = 15.0,
) -> Dict[str, Any]:
    """Виконує розширене тестування та обчислює метрики якості й проблемні кейси."""
    cases = test_cases if test_cases is not None else DEFAULT_TEST_CASES
    rows: List[Dict[str, Any]] = []
    decision_logs: List[Dict[str, Any]] = []
    valid_expected: List[int] = []
    valid_predicted: List[int] = []
    problem_cases: List[Dict[str, Any]] = []

    for idx, tc in enumerate(cases, 1):
        res = ai_predict_eta(
            distance_km=tc["distance_km"],
            traffic_status=tc["traffic_status"],
            weather_condition=tc["weather_condition"],
            is_rush_hour=tc["is_rush_hour"],
            goods_weight_kg=tc["goods_weight_kg"],
            model=model,
        )

        input_text = (
            f"{tc['distance_km']} км, "
            f"{tc['traffic_status']}, "
            f"{tc['weather_condition']}, "
            f"rush={tc['is_rush_hour']}, "
            f"{tc['goods_weight_kg']} кг"
        )

        if res["status"] == "fallback":
            rows.append(
                {
                    "№": idx,
                    "Вхідні дані": input_text,
                    "Очікуваний результат": "Відхилення даних",
                    "Результат системи": "Fallback",
                    "Оцінка": "Коректно відхилено",
                }
            )
            problem_cases.append(
                {
                    "№": idx,
                    "Тип": "Некоректні вхідні дані",
                    "Причина": res["reason"],
                }
            )
            decision_logs.append({"test_id": idx, "status": "fallback", "reason": res["reason"]})
        else:
            pred_sec = res["predicted_travel_time_sec"]
            expected_sec = tc["expected_sec"]
            error_pct = abs(expected_sec - pred_sec) / expected_sec * 100.0
            is_correct = error_pct <= error_threshold_pct

            valid_expected.append(expected_sec)
            valid_predicted.append(pred_sec)

            if not is_correct:
                problem_cases.append(
                    {
                        "№": idx,
                        "Тип": "Висока похибка прогнозу",
                        "Причина": f"Похибка становить {error_pct:.1f}%",
                    }
                )

            rows.append(
                {
                    "№": idx,
                    "Вхідні дані": input_text,
                    "Очікуваний результат": f"{expected_sec} сек",
                    "Результат системи": (
                        f"{pred_sec} сек "
                        f"(похибка {error_pct:.1f}%, "
                        f"confidence={res['confidence']})"
                    ),
                    "Оцінка": "Коректно" if is_correct else "Помилка",
                }
            )
            decision_logs.append({"test_id": idx, "status": "ok", **res})

    metrics: Dict[str, Any] = {}
    if valid_expected:
        mae = float(mean_absolute_error(valid_expected, valid_predicted))
        mape = float(mean_absolute_percentage_error(valid_expected, valid_predicted) * 100.0)
        correct_count = sum(
            abs(actual - predicted) / actual * 100.0 <= error_threshold_pct
            for actual, predicted in zip(valid_expected, valid_predicted)
        )
        accuracy = (correct_count / len(valid_expected)) * 100.0
        metrics = {
            "valid_count": len(valid_expected),
            "mae_sec": round(mae, 1),
            "mape_pct": round(mape, 2),
            "within_threshold_count": correct_count,
            "accuracy_pct": round(accuracy, 1),
        }

    return {
        "results_df": pd.DataFrame(rows),
        "metrics": metrics,
        "problem_cases": problem_cases,
        "decision_logs": decision_logs,
        "total_tests": len(cases),
        "fallback_count": len(cases) - len(valid_expected),
    }


def main() -> None:
    model, df_train = train_eta_model()
    print(f"Кількість навчальних записів: {len(df_train)}")
    print("Модель RandomForestRegressor успішно навчена.")

    report = run_evaluation(model=model)

    print("" + "=" * 80)
    print("ТАБЛИЦЯ РЕЗУЛЬТАТІВ ТЕСТУВАННЯ")
    print("=" * 80)
    print(report["results_df"].to_string(index=False))

    print("" + "=" * 80)
    print("ОЦІНКА ЯКОСТІ МОДЕЛІ")
    print("=" * 80)
    m = report["metrics"]
    if m:
        print(f"Кількість коректних тестів: {m['valid_count']}")
        print(f"MAE: {m['mae_sec']} сек")
        print(f"MAPE: {m['mape_pct']}%")
        print(f"Прогнози з похибкою до 15%: {m['within_threshold_count']}/{m['valid_count']}")
        print(f"Частка коректних прогнозів: {m['accuracy_pct']}%")

    print("" + "=" * 80)
    print("АНАЛІЗ ПРОБЛЕМНИХ РЕЗУЛЬТАТІВ")
    print("=" * 80)
    for item in report["problem_cases"]:
        print(f"Тест №{item['№']}")
        print(f"Тип проблеми: {item['Тип']}")
        print(f"Причина: {item['Причина']}")

    print("" + "=" * 80)
    print("ПРАВИЛА ВИКОРИСТАННЯ ПРОГНОЗУ")
    print("=" * 80)
    print("Confidence >= 0.80: автоматичне використання")
    print("Confidence >= 0.60: перевірка диспетчером")
    print("Confidence < 0.60: відхилення прогнозу")
    print("Додаткові правила:")
    print("Некоректні дані: відхилення прогнозу (fallback)")
    print("Похибка понад 15%: додатковий аналіз")
    print("Затримка >= 7 хв: запуск DP-03")
    print("Затримка >= 15 хв: запуск DP-05")

    print("" + "=" * 80)
    print("РЕЗУЛЬТАТИ ПРИЙНЯТТЯ РІШЕНЬ")
    print("=" * 80)
    for entry in report["decision_logs"]:
        tid = entry["test_id"]
        if entry["status"] == "fallback":
            print(f"Тест {tid}: ПРОГНОЗ ВІДХИЛЕНО")
            print(f"Причина: {entry['reason']}")
        else:
            print(f"Тест {tid}")
            print(f"Час доставки: {entry['predicted_travel_time_sec']} сек")
            print(f"Очікувана затримка: {entry['estimated_delay_min']} хв")
            print(f"Стабільність прогнозу: {entry['confidence']}")
            print(f"Рішення системи: {entry['decision']}")
            print(f"DP-03 (об'їзд): {'Так' if entry['trigger_dp03_reroute'] else 'Ні'}")
            print(f"DP-05 (SMS): {'Так' if entry['trigger_dp05_sms'] else 'Ні'}")

    print("" + "=" * 80)
    print("ПІДСУМОК ТЕСТУВАННЯ")
    print("=" * 80)
    print(f"Усього тестів: {report['total_tests']}")
    print(f"Коректних тестів із еталонним часом: {m.get('valid_count', 0)}")
    print(f"Перевірок некоректних даних: {report['fallback_count']}")
    print(f"Виявлено проблемних результатів: {len(report['problem_cases'])}")
    print("Тестування завершено.")


if __name__ == "__main__":
    main()