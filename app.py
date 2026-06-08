import streamlit as strl
import pandas as pd
from sklearn.linear_model import LinearRegression
import io

# ১. ওয়েবসাইটের টাইটেল ও ডিজাইন সেটআপ
strl.set_page_config(page_title="Mushroom Yield Predictor", layout="centered")

strl.title("🍄 Mushroom Yield Prediction Web App")
strl.write("Input the controlled laboratory environmental features below to predict the mushroom yield.")

# ২. ব্যাকএন্ডে ল্যাব ডেটা (ইনস্টল ছাড়া সরাসরি রান করার জন্য)
csv_data = """temperature,humidity,co2_level,substrate_moisture,yield_grams
24.0,80.0,600,65.0,450.5
24.5,82.0,610,66.0,465.0
23.8,78.0,590,64.0,430.2
25.0,85.0,650,68.0,480.1
22.5,75.0,550,62.0,390.8
26.0,72.0,700,60.0,350.4
23.0,84.0,580,67.0,455.3
25.2,81.0,625,65.5,462.9
21.8,70.0,520,58.0,310.2
24.2,79.5,605,64.5,445.7"""

df = pd.read_csv(io.StringIO(csv_data))
X = df[['temperature', 'humidity', 'co2_level', 'substrate_moisture']]
y = df['yield_grams']

# মডেল ট্রেইন করা
model = LinearRegression()
model.fit(X, y)

# ৩. ওয়েবসাইটের ইউজার ইন্টারফেস (Input Boxes)
strl.subheader("Input All Features Here")

# ইনপুট নেওয়ার ঘরসমূহ
temperature = strl.number_input("Average Temperature (°C)", min_value=15.0, max_value=40.0, value=24.0, step=0.1)
humidity = strl.number_input("Average Humidity (%)", min_value=50.0, max_value=100.0, value=80.0, step=0.1)
co2_level = strl.number_input("CO2 Level (ppm)", min_value=300, max_value=1500, value=600, step=10)
substrate_moisture = strl.number_input("Substrate Moisture (%)", min_value=40.0, max_value=90.0, value=65.0, step=0.1)

# ৪. প্রেডিকশন বাটন এবং আউটপুট প্রদর্শন
if strl.button("Predict Yield", type="primary"):
    # ইনপুট ডেটা ফরম্যাট করা
    input_data = pd.DataFrame([[temperature, humidity, co2_level, substrate_moisture]], 
                              columns=['temperature', 'humidity', 'co2_level', 'substrate_moisture'])
    
    # প্রেডিকশন করা
    prediction = model.predict(input_data)[0]
    
    # ফলাফল দেখানো
    strl.success(f"📈 Predicted Mushroom Yield: {prediction:.2f} Grams")
