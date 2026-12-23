
import os
import pandas as pd
import numpy as np

from demand_forecasting import DemandForecaster
from inventory_optimization import InventoryOptimizer


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class SupplyChainAI:

    def __init__(self):
        self.forecaster = DemandForecaster()
        self.optimizer = InventoryOptimizer()

        self.historical_data = pd.read_csv(
            os.path.join(
                BASE_DIR,
                "dataset",
                "retail_sales_data.csv"
            )
        )

        self.historical_data["date"] = pd.to_datetime(
            self.historical_data["date"]
        )

    def generate_inventory_recommendations(
        self,
        current_inventory,
        forecast_days=14
    ):

        forecasts = self.forecaster.forecast_future(
            historical_data=self.historical_data,
            days=forecast_days
        )

        demand_summary = self.historical_data.groupby(
            "product"
        )["units_sold"].agg(
            average_daily_demand="mean",
            demand_std="std"
        )

        lead_time = self.historical_data.groupby(
            "product"
        )["lead_time_days"].agg(
            average_lead_time="mean",
            lead_time_std="std"
        )

        recommendations = []

        for (store, product), group in forecasts.groupby(
            ["store", "product"]
        ):

            average_forecast = group["predicted_demand"].mean()

            total_forecast = group["predicted_demand"].sum()

            demand_std = demand_summary.loc[
                product, "demand_std"
            ]

            lead_time_mean = lead_time.loc[
                product, "average_lead_time"
            ]

            lead_time_std = lead_time.loc[
                product, "lead_time_std"
            ]

            stock_row = current_inventory[
                (current_inventory["store"] == store)
                & (current_inventory["product"] == product)
            ]

            if stock_row.empty:
                continue

            current_stock = float(
                stock_row.iloc[0]["current_stock"]
            )

            safety_stock = self.optimizer.calculate_safety_stock(
                average_daily_demand=average_forecast,
                demand_std=demand_std,
                average_lead_time=lead_time_mean,
                lead_time_std=lead_time_std
            )

            reorder_point = self.optimizer.calculate_reorder_point(
                average_daily_forecast=average_forecast,
                average_lead_time=lead_time_mean,
                safety_stock=safety_stock
            )

            target_stock = self.optimizer.calculate_target_stock(
                total_forecasted_demand=total_forecast,
                safety_stock=safety_stock
            )

            result = self.optimizer.generate_recommendation(
                current_stock=current_stock,
                reorder_point=reorder_point,
                target_stock=target_stock
            )

            recommendations.append({
                "store": store,
                "product": product,
                "current_stock": int(current_stock),
                "average_daily_forecast": round(
                    average_forecast, 2
                ),
                "total_forecasted_demand": int(
                    np.ceil(total_forecast)
                ),
                "safety_stock": safety_stock,
                "reorder_point": reorder_point,
                "target_stock": target_stock,
                **result
            })

        return pd.DataFrame(recommendations)
