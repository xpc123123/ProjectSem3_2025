import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load preprocessed sensor data
df = pd.read_csv("preprocessed_soil_data.csv", encoding="utf-8")
df["Timestamp"] = pd.to_datetime(df["Timestamp"])  # Convert to datetime format for time series plot

# Step 1: Descriptive Statistical Analysis (Project Mandatory Requirement)
statistical_analysis = df[["Soil_Moisture_Denoised","Temp_Denoised"]].describe()
print("="*60)
print("Descriptive Statistical Analysis Results (Core Metrics: Mean, Std, Min, Max, Median)")
print(statistical_analysis)
print("="*60)

# Step 2: Time Series Visualization - Soil Moisture & Temperature Trend Plot
plt.figure(figsize=(12, 8))

# Subplot 1: Soil Moisture Time Series Trend
plt.subplot(2,1,1)
plt.plot(df["Timestamp"], df["Soil_Moisture_Normalized"], color="darkgreen", linewidth=2, label="Soil Moisture (Normalized)")
plt.title("Soil Moisture Trend Over 48 Hours Collection Period", fontsize=14, pad=20)
plt.xlabel("Collection Time")
plt.ylabel("Soil Moisture [0,1]")
plt.grid(True, alpha=0.3)
plt.legend()

# Subplot 2: Ambient Temperature Time Series Trend
plt.subplot(2,1,2)
plt.plot(df["Timestamp"], df["Temp_Normalized"], color="coral", linewidth=2, label="Ambient Temperature (Normalized)")
plt.title("Ambient Temperature Trend Over 48 Hours Collection Period", fontsize=14, pad=20)
plt.xlabel("Collection Time")
plt.ylabel("Ambient Temperature [0,1]")
plt.grid(True, alpha=0.3)
plt.legend()

# Adjust layout to avoid overlapping
plt.tight_layout()
# Save the plot as high-resolution PNG file
plt.savefig("time_series_plot.png", dpi=300, bbox_inches="tight")
plt.show()

print("Data Analysis Completed! Statistical results printed in terminal, Time Series Plot saved as time_series_plot.png")
