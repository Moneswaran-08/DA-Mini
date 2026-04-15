import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error

df = pd.read_csv("damini.csv")

df["Date"] = pd.to_datetime(df["Date"])
df.set_index("Date", inplace=True)

df["Moving_Avg"] = df["Sales_Quantity"].rolling(window=3).mean()

df["Time"] = np.arange(len(df))
coeff = np.polyfit(df["Time"], df["Sales_Quantity"], 1)
trend = np.poly1d(coeff)
df["Trend"] = trend(df["Time"])

forecast_ma = df["Moving_Avg"].iloc[-1]
forecast_trend = trend(len(df))

df_dropna = df.dropna()
mae = mean_absolute_error(df_dropna["Sales_Quantity"], df_dropna["Moving_Avg"])

print("MOVING AVERAGE FORECAST:", round(forecast_ma, 2))
print("TREND FORECAST:", round(forecast_trend, 2))
print("MAE:", round(mae, 2))

plt.figure()
plt.plot(df.index, df["Sales_Quantity"], label="Actual")
plt.plot(df.index, df["Moving_Avg"], label="Moving Avg")
plt.plot(df.index, df["Trend"], label="Trend")
plt.legend()
plt.title("Product Demand Forecasting")
plt.xticks(rotation=45)
plt.show()
