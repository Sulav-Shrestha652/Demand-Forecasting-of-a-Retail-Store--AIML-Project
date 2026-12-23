
import pandas as pd
import joblib
import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "demand_forecasting_model.pkl"
)

FEATURES_PATH = os.path.join(
    BASE_DIR, "models", "demand_forecasting_features.pkl"
)


class DemandForecaster:

    def __init__(self):
        self.model = joblib.load(MODEL_PATH)
        self.features = joblib.load(FEATURES_PATH)

    def predict(self, input_data):

        if isinstance(input_data, dict):
            input_data = pd.DataFrame([input_data])

        missing_features = [
            feature for feature in self.features
            if feature not in input_data.columns
        ]

        if missing_features:
            raise ValueError(
                f"Missing features: {missing_features}"
            )

        X = input_data[self.features].copy()
        predictions = self.model.predict(X)

        return np.maximum(predictions, 0)

    def forecast_future(
        self,
        historical_data,
        days=14,
        future_price=None,
        future_promo=0
    ):

        history = historical_data.copy()
        history["date"] = pd.to_datetime(history["date"])
        history = history.sort_values("date")

        required = [
            "date", "store", "product", "category",
            "units_sold", "unit_price", "is_promo"
        ]

        missing = [
            col for col in required if col not in history.columns
        ]

        if missing:
            raise ValueError(f"Missing columns: {missing}")

        results = []

        for (store, product), group in history.groupby(
            ["store", "product"]
        ):

            group = group.sort_values("date").copy()
            group = group.dropna(subset=["units_sold"])

            if len(group) < 28:
                continue

            category = group["category"].iloc[-1]
            price = (
                future_price
                if future_price is not None
                else group["unit_price"].iloc[-1]
            )

            sales_history = list(
                group["units_sold"].astype(float)
            )

            last_date = group["date"].max()

            for day in range(1, days + 1):

                forecast_date = last_date + pd.Timedelta(days=day)

                features = {
                    "store": store,
                    "product": product,
                    "category": category,
                    "unit_price": price,
                    "is_promo": future_promo,
                    "is_weekend": int(forecast_date.weekday() >= 5),
                    "month": forecast_date.month,
                    "weekday": forecast_date.weekday(),
                    "year": forecast_date.year,
                    "day": forecast_date.day,
                    "quarter": forecast_date.quarter,
                    "Sales_Lag_1": sales_history[-1],
                    "Sales_Lag_7": sales_history[-7],
                    "Sales_Lag_14": sales_history[-14],
                    "Sales_Lag_28": sales_history[-28],
                    "Sales_Rolling_7": np.mean(sales_history[-7:]),
                    "Sales_Rolling_28": np.mean(sales_history[-28:])
                }

                prediction = float(self.predict(features)[0])
                prediction = max(0, prediction)

                sales_history.append(prediction)

                results.append({
                    "date": forecast_date,
                    "store": store,
                    "product": product,
                    "predicted_demand": prediction
                })

        return pd.DataFrame(results)
