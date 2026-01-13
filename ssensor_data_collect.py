import RPi.GPIO as GPIO
import Adafruit_DHT
import pandas as pd
import time
from datetime import datetime
import os

# Hardware Parameter Configuration
GPIO.setmode(GPIO.BOARD)
GPIO.setwarnings(False)
SOIL_PIN = 32             # Soil moisture sensor AO pin connected to GPIO32
DHT_PIN = 7               # DHT11 Temperature & Humidity sensor pin connected to GPIO7
DHT_SENSOR = Adafruit_DHT.DHT11

# Collection Parameter Configuration
COLLECT_INTERVAL = 1800   # Collection interval: 30 minutes = 1800 seconds
COLLECT_DURATION = 48     # Collection duration: 48 hours (Meet the project requirement ≥ 2 days)
TOTAL_TIMES = int((COLLECT_DURATION * 3600) / COLLECT_INTERVAL) # Total collection times

# Data storage list
data_list = []

print("Start collecting soil moisture and ambient temperature data...")
print(f"Collection Duration: {COLLECT_DURATION}h, Collection Interval: 30mins, Total Times: {TOTAL_TIMES}")
print("="*50)

try:
    for i in range(TOTAL_TIMES):
        # Get current time stamp
        current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # Collect soil moisture value (0-1023, lower value = higher soil moisture)
        soil_value = GPIO.input(SOIL_PIN)
        soil_moisture = int(round(soil_value * 1023))
        
        # Collect ambient temperature and humidity data
        humidity, temperature = Adafruit_DHT.read_retry(DHT_SENSOR, DHT_PIN)
        
        # Data cleaning: filter abnormal values
        if temperature is not None and humidity is not None:
            temp_val = round(temperature, 2)
            humi_val = round(humidity, 2)
        else:
            temp_val = 0.0
            humi_val = 0.0
        
        # Append collected data to list
        data_list.append({
            "Timestamp": current_time,
            "Soil_Moisture": soil_moisture,
            "Ambient_Temp(℃)": temp_val,
            "Ambient_Humidity(%)": humi_val
        })
        
        # Print collection log
        print(f"Collection {i+1} | {current_time} | Soil Moisture: {soil_moisture} | Temperature: {temp_val}℃")
        
        # Wait for next collection
        time.sleep(COLLECT_INTERVAL)

# Manual stop collection (Press Ctrl + C)
except KeyboardInterrupt:
    print("\nCollection stopped manually!")

finally:
    # Release GPIO port resources
    GPIO.cleanup()
    # Save all collected data to CSV file
    df = pd.DataFrame(data_list)
    df.to_csv("soil_temp_data.csv", index=False, encoding="utf-8")
    print("="*50)
    print(f"Data collection completed! Data saved to soil_temp_data.csv, Total data rows: {len(data_list)}")
