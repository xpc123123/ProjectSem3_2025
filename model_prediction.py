import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

# Data Preparation - Load preprocessed data
df = pd.read_csv("preprocessed_soil_data.csv", encoding="utf-8")
# Extract features and target: Use temperature to predict soil moisture
X = df[["Temp_Normalized"]].values  # Feature: Normalized Temperature
y = df["Soil_Moisture_Normalized"].values  # Target: Normalized Soil Moisture

# Split train and test dataset (8:2 ratio, no shuffle for time series data)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

# ====================== Model 1: Simple Linear Regression (12h Soil Moisture Forecast) ======================
print("="*60)
print("Start Training Linear Regression Model - 12 Hours Soil Moisture Prediction")
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
# Generate prediction results
lr_pred = lr_model.predict(X_test)
# Calculate model evaluation metrics
lr_mse = mean_squared_error(y_test, lr_pred)
lr_r2 = r2_score(y_test, lr_pred)
print(f"Linear Regression - MSE: {lr_mse:.4f} | R² Score: {lr_r2:.4f}")
print("Linear Regression Prediction Completed!")

# ====================== Model 2: Lightweight LSTM Time Series Model (Periodic Prediction) ======================
print("="*60)
print("Start Training Lightweight LSTM Model - Periodic Soil Moisture Prediction")
# Convert data to sequence format for LSTM input: [samples, time_steps, features]
def create_seq_data(data, seq_len=6):
    X_seq, y_seq = [], []
    for i in range(len(data)-seq_len):
        X_seq.append(data[i:i+seq_len])
        y_seq.append(data[i+seq_len])
    return np.array(X_seq), np.array(y_seq)

# Set sequence length =6 (correspond to 3 hours, match 30 mins collection frequency)
seq_len = 6
X_lstm, y_lstm = create_seq_data(y, seq_len)
# Split LSTM train and test set
X_lstm_train, X_lstm_test, y_lstm_train, y_lstm_test = train_test_split(X_lstm, y_lstm, test_size=0.2, shuffle=False)

# Reshape data to fit LSTM input format
X_lstm_train = X_lstm_train.reshape(X_lstm_train.shape[0], X_lstm_train.shape[1], 1)
X_lstm_test = X_lstm_test.reshape(X_lstm_test.shape[0], X_lstm_test.shape[1], 1)

# Build Lightweight LSTM Model (Fit Raspberry Pi computing power, no deep layers)
lstm_model = Sequential()
lstm_model.add(LSTM(32, input_shape=(seq_len, 1), return_sequences=False))
lstm_model.add(Dropout(0.2))
lstm_model.add(Dense(16, activation="relu"))
lstm_model.add(Dense(1))
lstm_model.compile(optimizer="adam", loss="mse")

# Train LSTM model
lstm_model.fit(X_lstm_train, y_lstm_train, epochs=10, batch_size=8, verbose=1)
# Generate LSTM prediction results
lstm_pred = lstm_model.predict(X_lstm_test)
# Calculate LSTM model evaluation metrics
lstm_mse = mean_squared_error(y_lstm_test, lstm_pred)
lstm_r2 = r2_score(y_lstm_test, lstm_pred)
print(f"LSTM Time Series Model - MSE: {lstm_mse:.4f} | R² Score: {lstm_r2:.4f}")
print("LSTM Model Prediction Completed!")

# ====================== Visualization: True Value VS Predicted Value ======================
plt.figure(figsize=(14, 10))

# Subplot 1: Linear Regression Prediction Result
plt.subplot(2,1,1)
plt.plot(y_test, color="darkblue", label="True Moisture Value", linewidth=2)
plt.plot(lr_pred, color="red", label="Linear Regression Predicted Value", linestyle="--", linewidth=2)
plt.title("Linear Regression - Soil Moisture Prediction (True VS Predicted)", fontsize=14)
plt.xlabel("Test Set Samples")
plt.ylabel("Soil Moisture [0,1]")
plt.legend()
plt.grid(alpha=0.3)

# Subplot 2: LSTM Prediction Result
plt.subplot(2,1,2)
plt.plot(y_lstm_test, color="darkgreen", label="True Moisture Value", linewidth=2)
plt.plot(lstm_pred, color="orange", label="LSTM Predicted Value", linestyle="--", linewidth=2)
plt.title("LSTM Time Series - Soil Moisture Prediction (True VS Predicted)", fontsize=14)
plt.xlabel("Test Set Samples")
plt.ylabel("Soil Moisture [0,1]")
plt.legend()
plt.grid(alpha=0.3)

# Adjust layout
plt.tight_layout()
# Save prediction plot
plt.savefig("prediction_result.png", dpi=300, bbox_inches="tight")
plt.show()

print("="*60)
print("All Model Training and Prediction Completed! Prediction plot saved as prediction_result.png")
