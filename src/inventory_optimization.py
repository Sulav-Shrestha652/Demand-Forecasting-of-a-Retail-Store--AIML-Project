
import numpy as np
import pandas as pd


class InventoryOptimizer:

    def __init__(self, service_level_z=1.645, coverage_days=14):
        self.z = service_level_z
        self.coverage_days = coverage_days

    def calculate_safety_stock(
        self,
        average_daily_demand,
        demand_std,
        average_lead_time,
        lead_time_std
    ):
        safety_stock = self.z * np.sqrt(
            average_lead_time * demand_std**2
            + average_daily_demand**2 * lead_time_std**2
        )

        return int(np.ceil(safety_stock))

    def calculate_reorder_point(
        self,
        average_daily_forecast,
        average_lead_time,
        safety_stock
    ):
        reorder_point = (
            average_daily_forecast * average_lead_time
            + safety_stock
        )

        return int(np.ceil(reorder_point))

    def calculate_target_stock(
        self,
        total_forecasted_demand,
        safety_stock
    ):
        return int(np.ceil(
            total_forecasted_demand + safety_stock
        ))

    def generate_recommendation(
        self,
        current_stock,
        reorder_point,
        target_stock
    ):
        if current_stock <= reorder_point:
            status = "REORDER REQUIRED"
            order_quantity = max(
                0, target_stock - current_stock
            )
        else:
            status = "STOCK SUFFICIENT"
            order_quantity = 0

        return {
            "reorder_status": status,
            "recommended_order_quantity": int(order_quantity)
        }
