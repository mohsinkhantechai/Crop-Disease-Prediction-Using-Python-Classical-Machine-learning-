# crop_disease_pakistan.py
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
from datetime import datetime
from flask import Flask, render_template, request
import tempfile
import base64
import io

# ==============================
# EMBEDDED SYNTHETIC DATASET (CSV as string)
# Realistic for Pakistan: wheat, rice, cotton, etc.
# ==============================
csv_data = """crop,temperature,humidity,soil_ph,rainfall,leaf_color,spots,season,disease
wheat,22,65,6.8,40,yellow,yes,rabi,Rust
wheat,18,70,7.0,30,green,no,rabi,Healthy
wheat,25,60,6.5,50,brown,yes,rabi,Blast
rice,30,85,6.2,120,brown,yes,kharif,Blast
rice,28,90,6.0,140,yellow,yes,kharif,Brown Spot
rice,32,80,6.5,100,green,no,kharif,Healthy
maize,26,75,6.3,80,yellow,yes,kharif,Leaf Blight
maize,24,70,6.4,70,green,no,kharif,Healthy
sugarcane,33,70,7.2,90,brown,yes,kharif,Red Rot
sugarcane,35,65,7.5,60,green,no,kharif,Healthy
cotton,35,70,7.5,60,brown,yes,kharif,Boll Rot
cotton,37,65,7.8,50,yellow,yes,kharif,Wilt
wheat,20,68,6.9,35,yellow,yes,rabi,Rust
rice,29,88,6.1,130,brown,yes,kharif,Blast
cotton,36,68,7.6,55,yellow,yes,kharif,Wilt
maize,27,78,6.2,85,brown,yes,kharif,Leaf Blight
sugarcane,34,72,7.3,85,brown,yes,kharif,Red Rot
wheat,19,72,7.1,25,green,no,rabi,Healthy
rice,31,82,6.4,110,green,no,kharif,Healthy
cotton,34,72,7.4,65,green,no,kharif,Healthy
wheat,23,62,6.6,45,yellow,yes,rabi,Rust
rice,27,92,5.9,150,brown,yes,kharif,Brown Spot
maize,25,73,6.5,75,green,no,kharif,Healthy
sugarcane,32,75,7.0,100,yellow,yes,kharif,Red Rot
cotton,38,60,8.0,40,yellow,yes,kharif,Wilt
wheat,21,67,6.7,38,brown,yes,rabi,Blast
rice,33,78,6.6,90,green,no,kharif,Healthy
maize,28,76,6.1,90,yellow,yes,kharif,Leaf Blight
sugarcane,36,68,7.7,50,green,no,kharif,Healthy
cotton,33,75,7.2,70,brown,yes,kharif,Boll Rot"""

# Load dataset from string
df = pd.read_csv(io.StringIO(csv_data))

# Add more rows by duplicating and adding noise (to reach ~200 rows)
np.random.seed(42)
original_len = len(df)
extra_rows = []
for _ in range(170):  # 30 + 170 = 200
    row = df.iloc[np.random.randint(original_len)].copy()
    # Add small noise to numerical values
    row['temperature'] = max(15, min(40, int(row['temperature'] + np.random.randint(-3, 4))))
    row['humidity'] = max(40, min(95, int(row['humidity'] + np.random.randint(-5, 6))))
    row['soil_ph'] = round(max(5.5, min(8.0, row['soil_ph'] + np.random.uniform(-0.3, 0.3))), 1)
    row['rainfall'] = max(20, min(150, int(row['rainfall'] + np.random.randint(-10, 11))))
    extra_rows.append(row)

df = pd.concat([df, pd.DataFrame(extra_rows)], ignore_index=True)

# ==============================
# PREPROCESSING & TRAINING
# ==============================

label_encoders = {}
categorical_cols = ['crop', 'leaf_color', 'spots', 'season', 'disease']

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

X = df.drop('disease', axis=1)
y = df['disease']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
num_cols = ['temperature', 'humidity', 'soil_ph', 'rainfall']
X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()
X_train_scaled[num_cols] = scaler.fit_transform(X_train[num_cols])
X_test_scaled[num_cols] = scaler.transform(X_test[num_cols])

# Train models
dt = DecisionTreeClassifier(random_state=42)
rf = RandomForestClassifier(n_estimators=100, random_state=42)
dt.fit(X_train_scaled, y_train)
rf.fit(X_train_scaled, y_train)

# Evaluate
dt_acc = accuracy_score(y_test, dt.predict(X_test_scaled))
rf_acc = accuracy_score(y_test, rf.predict(X_test_scaled))

print(f"\n{'='*60}")
print(f"✅ Decision Tree Accuracy: {dt_acc:.2%}")
print(f"✅ Random Forest Accuracy: {rf_acc:.2%}")

best_model = rf if rf_acc >= dt_acc else dt
best_name = "Random Forest" if rf_acc >= dt_acc else "Decision Tree"
print(f"🏆 Best Model Selected: {best_name}")
print(f"{'='*60}\n")

# Save model artifacts in memory (temp)
model_dir = tempfile.mkdtemp()
joblib.dump(best_model, os.path.join(model_dir, 'best_model.pkl'))
joblib.dump(scaler, os.path.join(model_dir, 'scaler.pkl'))
joblib.dump(label_encoders, os.path.join(model_dir, 'label_encoders.pkl'))

# ==============================
# FLASK WEB APP
# ==============================

app = Flask(__name__)

# Load artifacts
model = joblib.load(os.path.join(model_dir, 'best_model.pkl'))
scaler = joblib.load(os.path.join(model_dir, 'scaler.pkl'))
label_encoders = joblib.load(os.path.join(model_dir, 'label_encoders.pkl'))
disease_classes = label_encoders['disease'].classes_

# Urdu treatment suggestions
treatments_urdu = {
    'Healthy': 'آپ کی فصل صحت مند ہے۔ کوئی علاج کی ضرورت نہیں۔',
    'Rust': 'زردی کے لیے فنگی سائیڈ (جیسے ترائیڈیمیفون) کا استعمال کریں۔',
    'Blast': 'بلاسٹ کے لیے کاربنڈازم یا ایزوزولین فنگی سائیڈ استعمال کریں۔',
    'Brown Spot': 'براؤن اسپاٹ کے لیے مینکوزیب سپرے کریں۔',
    'Leaf Blight': 'لیف بائٹ کے لیے کاپر آکسی کلورائیڈ سپرے کریں۔',
    'Red Rot': 'سرخ سڑن کے لیے فنگی سائیڈ کا استعمال کریں اور متاثرہ گنے کاٹ دیں۔',
    'Boll Rot': 'بول روٹ کے لیے کاربنڈازم سپرے کریں۔',
    'Wilt': 'وِلٹ کے لیے بیج کو کاربنڈازم سے سینک دیں اور نشیبی علاقوں سے پانی نکالیں۔'
}

# Create HTML template in temp folder
template_dir = os.path.join(tempfile.mkdtemp(), 'templates')
os.makedirs(template_dir, exist_ok=True)

html_template = '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Crop Disease Prediction - Pakistan</title>
    <style>
        * { box-sizing: border-box; }
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(to bottom, #e0f7e0, #ffffff);
            margin: 0;
            padding: 20px;
            color: #333;
        }
        .container {
            max-width: 800px;
            margin: 0 auto;
            background: white;
            padding: 30px;
            border-radius: 15px;
            box-shadow: 0 4px 20px rgba(0,0,0,0.1);
        }
        h1 {
            text-align: center;
            color: #1b5e20;
            margin-bottom: 5px;
            font-size: 28px;
        }
        .subtitle {
            text-align: center;
            color: #388e3c;
            margin-top: -10px;
            font-size: 18px;
            margin-bottom: 25px;
        }
        .form-group {
            margin-bottom: 15px;
            display: flex;
            flex-wrap: wrap;
            align-items: center;
        }
        label {
            width: 240px;
            font-weight: 600;
            margin-bottom: 5px;
        }
        select, input {
            width: 250px;
            padding: 10px;
            border: 1px solid #ccc;
            border-radius: 6px;
            font-size: 15px;
        }
        .btn {
            background: #2e7d32;
            color: white;
            border: none;
            padding: 12px 30px;
            font-size: 17px;
            border-radius: 8px;
            cursor: pointer;
            display: block;
            margin: 25px auto 20px;
            width: 280px;
            transition: background 0.3s;
        }
        .btn:hover {
            background: #1b5e20;
        }
        .result-box {
            background: #f1f8e9;
            border-left: 5px solid #4caf50;
            padding: 20px;
            margin-top: 25px;
            border-radius: 8px;
            font-size: 16px;
        }
        .result-title {
            font-weight: bold;
            color: #2e7d32;
            margin-bottom: 10px;
            font-size: 18px;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🌾 Crop Disease Prediction for Pakistani Farmers</h1>
        <div class="subtitle">پاکستانی کسانوں کے لیے فصل کی بیماری کی پیشن گوئی</div>

        <form method="POST">
            <div class="form-group">
                <label>Crop / فصل:</label>
                <select name="crop" required>
                    <option value="wheat">Wheat / گندم</option>
                    <option value="rice">Rice / چاول</option>
                    <option value="maize">Maize / مکئی</option>
                    <option value="sugarcane">Sugarcane / گنّا</option>
                    <option value="cotton">Cotton / سوت</option>
                </select>
            </div>

            <div class="form-group">
                <label>Temperature (°C) / درجہ حرارت:</label>
                <input type="number" name="temperature" step="0.1" min="10" max="45" value="25" required>
            </div>

            <div class="form-group">
                <label>Humidity (%) / نمی:</label>
                <input type="number" name="humidity" min="30" max="100" value="70" required>
            </div>

            <div class="form-group">
                <label>Soil pH / مٹی کا pH:</label>
                <input type="number" name="soil_ph" step="0.1" min="5.0" max="8.5" value="6.5" required>
            </div>

            <div class="form-group">
                <label>Rainfall (mm) / بارش:</label>
                <input type="number" name="rainfall" min="0" max="200" value="50" required>
            </div>

            <div class="form-group">
                <label>Leaf Color / پتے کا رنگ:</label>
                <select name="leaf_color" required>
                    <option value="green">Green / سبز</option>
                    <option value="yellow">Yellow / پیلا</option>
                    <option value="brown">Brown / بھورا</option>
                </select>
            </div>

            <div class="form-group">
                <label>Spots on Leaf? / پتے پر دھبے؟:</label>
                <select name="spots" required>
                    <option value="no">No / نہیں</option>
                    <option value="yes">Yes / ہاں</option>
                </select>
            </div>

            <div class="form-group">
                <label>Season / موسم:</label>
                <select name="season" required>
                    <option value="rabi">Rabi / رَبیع</option>
                    <option value="kharif">Kharif / خَریف</option>
                </select>
            </div>

            <button type="submit" class="btn">Predict Disease / بیماری کی پیشن گوئی کریں</button>
        </form>

        {% if prediction %}
        <div class="result-box">
            <div class="result-title">Prediction Result / پیشن گوئی کا نتیجہ</div>
            <p><strong>Disease / بیماری:</strong> {{ prediction }}</p>
            <p><strong>Treatment Suggestion / علاج کی تجویز:</strong><br>{{ treatment }}</p>
        </div>
        {% endif %}
    </div>
</body>
</html>
'''

# Save template
with open(os.path.join(template_dir, 'index.html'), 'w', encoding='utf-8') as f:
    f.write(html_template)

app.template_folder = template_dir

# History file
history_file = os.path.join(tempfile.gettempdir(), 'crop_prediction_history.csv')

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    treatment = None
    if request.method == 'POST':
        try:
            data = request.form
            input_df = pd.DataFrame([{
                'crop': data['crop'],
                'temperature': float(data['temperature']),
                'humidity': float(data['humidity']),
                'soil_ph': float(data['soil_ph']),
                'rainfall': float(data['rainfall']),
                'leaf_color': data['leaf_color'],
                'spots': data['spots'],
                'season': data['season']
            }])

            # Encode categoricals
            for col in ['crop', 'leaf_color', 'spots', 'season']:
                input_df[col] = label_encoders[col].transform(input_df[col])

            # Scale numericals
            num_cols = ['temperature', 'humidity', 'soil_ph', 'rainfall']
            input_df[num_cols] = scaler.transform(input_df[num_cols])

            # Predict
            pred = model.predict(input_df)[0]
            disease = disease_classes[pred]
            prediction = disease
            treatment = treatments_urdu.get(disease, 'علاج کی معلومات دستیاب نہیں۔')

            # Save to history
            record = {
                'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                'predicted_disease': disease,
                'crop': data['crop'],
                'temperature': data['temperature'],
                'humidity': data['humidity'],
                'soil_ph': data['soil_ph'],
                'rainfall': data['rainfall'],
                'leaf_color': data['leaf_color'],
                'spots': data['spots'],
                'season': data['season']
            }
            hist_df = pd.DataFrame([record])
            if os.path.exists(history_file):
                hist_df.to_csv(history_file, mode='a', header=False, index=False)
            else:
                hist_df.to_csv(history_file, index=False)

        except Exception as e:
            prediction = "Prediction Error"
            treatment = f"Error: {str(e)}"

    return render_template('index.html', prediction=prediction, treatment=treatment)

# ==============================
# RUN
# ==============================

if __name__ == '__main__':
    print("🌱 Crop Disease Prediction System for Pakistan")
    print("📊 Dataset loaded with {} rows".format(len(df)))
    print("🤖 Best Model: {} (Accuracy: {:.2%})".format(
        "Random Forest" if rf_acc >= dt_acc else "Decision Tree",
        max(dt_acc, rf_acc)
    ))
    print("\n🌐 Starting web server at http://127.0.0.1:5000")
    print("🛑 Press CTRL+C to stop.\n")
    app.run(debug=False, use_reloader=False)