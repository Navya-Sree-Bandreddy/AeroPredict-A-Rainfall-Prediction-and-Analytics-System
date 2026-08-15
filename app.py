import os
import pickle
import sqlite3
import pandas as pd
import numpy as np
from datetime import datetime
from flask import Flask, render_template, request, redirect, url_for, jsonify, Response

app = Flask(__name__)

# Paths
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'model', 'rainfall_prediction_model.pkl')
DB_PATH = os.path.join(BASE_DIR, 'database', 'rainfall.db')

# Ensure directories exist
os.makedirs(os.path.join(BASE_DIR, 'database'), exist_ok=True)

# Load model
model = None
feature_names = []
feature_importances = {}

try:
    with open(MODEL_PATH, 'rb') as f:
        model_data = pickle.load(f)
    
    if isinstance(model_data, dict):
        model = model_data.get('model')
        feature_names = model_data.get('feature_names', [])
    else:
        model = model_data
        # Fallback features if not in dict
        feature_names = ['pressure', 'dewpoint', 'humidity', 'cloud', 'sunshine', 'winddirection', 'windspeed']
    
    # Calculate feature importances
    if model and hasattr(model, 'feature_importances_'):
        importances = list(model.feature_importances_)
        # map features to their importances
        feature_importances = {name: float(imp) for name, imp in zip(feature_names, importances)}
        # sort descending
        feature_importances = dict(sorted(feature_importances.items(), key=lambda item: item[1], reverse=True))
    else:
        # Dummy importances if model lacks it
        feature_importances = {name: 1.0 / len(feature_names) for name in feature_names}
except Exception as e:
    print(f"Error loading machine learning model: {e}")

# Database Initialization
def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            pressure REAL,
            dewpoint REAL,
            humidity REAL,
            cloud REAL,
            sunshine REAL,
            winddirection REAL,
            windspeed REAL,
            prediction TEXT,
            confidence REAL,
            actual_result TEXT,
            prediction_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    conn.commit()
    conn.close()

init_db()

# Prediction Explanation Engine
def explain_prediction(inputs, pred_text):
    explanation = []
    
    # Base reference values (calculated from training split thresholds)
    pressure = float(inputs.get('pressure', 1015))
    dewpoint = float(inputs.get('dewpoint', 18))
    humidity = float(inputs.get('humidity', 75))
    cloud = float(inputs.get('cloud', 60))
    sunshine = float(inputs.get('sunshine', 5.0))
    windspeed = float(inputs.get('windspeed', 20))
    
    if pred_text == "Rain":
        # Explain why rain is likely
        reasons = []
        if humidity > 78:
            reasons.append(f"Relative humidity is high ({humidity}%), providing substantial moisture in the atmosphere.")
        elif humidity > 70:
            reasons.append(f"Humidity is moderately high ({humidity}%), creating favorable conditions for condensation.")
            
        if cloud > 69:
            reasons.append(f"Cloud cover is heavy ({cloud}%), indicating significant moisture condensation and cloud build-up.")
        elif cloud > 50:
            reasons.append(f"Cloud cover is moderate ({cloud}%), showing cloud formations in the region.")
            
        if sunshine < 4.0:
            reasons.append(f"Sunshine duration is low ({sunshine} hours), suggesting persistent cloud blocking and solar radiation loss.")
            
        if pressure < 1015:
            reasons.append(f"Barometric pressure is low ({pressure} hPa), which draws in surrounding air and promotes upward rising air currents.")
            
        if windspeed > 25:
            reasons.append(f"Wind speed is elevated ({windspeed} km/h), facilitating atmospheric mixing and storm system movement.")

        # Default fallback if nothing matches thresholds
        if not reasons:
            reasons.append(f"The combination of moisture level ({humidity}%), overcast sky ({cloud}%), and atmospheric pressure ({pressure} hPa) strongly indicates precipitation.")
        
        explanation = reasons[:3]
    else:
        # Explain why no rain is likely
        reasons = []
        if humidity <= 70:
            reasons.append(f"Relative humidity is moderate to low ({humidity}%), meaning the air is too dry to support sustainable rainfall.")
            
        if cloud <= 50:
            reasons.append(f"Cloud cover is minimal ({cloud}%), indicating clear skies and insufficient condensation.")
            
        if sunshine >= 6.0:
            reasons.append(f"Sunshine duration is high ({sunshine} hours), radiating and stabilizing the lower atmosphere.")
            
        if pressure >= 1015:
            reasons.append(f"High barometric pressure ({pressure} hPa) creates downward air currents (subsidence), suppressing cloud development.")
            
        if windspeed < 15:
            reasons.append(f"Wind speed is calm ({windspeed} km/h), showing stable atmospheric conditions without frontal activity.")
            
        # Default fallback
        if not reasons:
            reasons.append(f"High atmospheric stability, moderate humidity ({humidity}%), and low overall cloud volume prevent rainfall.")
            
        explanation = reasons[:3]
        
    return explanation

# Context processor for templates
@app.context_processor
def inject_now():
    return {'now': datetime.utcnow()}

# Web Routes
@app.route('/')
def home():
    # Calculate some brief model stats from DB for home overview
    try:
        conn = get_db_connection()
        total_p = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        conn.close()
    except Exception:
        total_p = 0

    return render_template(
        'home.html', 
        total_predictions=total_p, 
        feature_names=feature_names,
        feature_importances=feature_importances
    )

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'POST':
        try:
            # Extract inputs
            inputs = {
                'pressure': float(request.form.get('pressure', 1015)),
                'dewpoint': float(request.form.get('dewpoint', 18)),
                'humidity': float(request.form.get('humidity', 75)),
                'cloud': float(request.form.get('cloud', 60)),
                'sunshine': float(request.form.get('sunshine', 5.0)),
                'winddirection': float(request.form.get('winddirection', 90)),
                'windspeed': float(request.form.get('windspeed', 20))
            }
            
            # Predict
            if model:
                # Prepare DataFrame for scikit-learn
                input_df = pd.DataFrame([inputs], columns=feature_names)
                pred_val = model.predict(input_df)[0] # 0 or 1
                pred_proba = model.predict_proba(input_df)[0] # [prob_0, prob_1]
                
                pred_text = "Rain" if pred_val == 1 else "No Rain"
                confidence = float(pred_proba[1] if pred_val == 1 else pred_proba[0]) * 100
            else:
                # Mock prediction if model failed to load
                pred_text = "Rain" if inputs['humidity'] > 75 and inputs['cloud'] > 60 else "No Rain"
                confidence = 80.0
            
            # Save to Database
            conn = get_db_connection()
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO predictions (pressure, dewpoint, humidity, cloud, sunshine, winddirection, windspeed, prediction, confidence)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                inputs['pressure'],
                inputs['dewpoint'],
                inputs['humidity'],
                inputs['cloud'],
                inputs['sunshine'],
                inputs['winddirection'],
                inputs['windspeed'],
                pred_text,
                round(confidence, 1)
            ))
            prediction_id = cursor.lastrowid
            conn.commit()
            conn.close()
            
            return redirect(url_for('result', prediction_id=prediction_id))
            
        except Exception as e:
            return render_template('predict.html', error=f"Prediction error: {str(e)}")
            
    return render_template('predict.html')

@app.route('/result/<int:prediction_id>')
def result(prediction_id):
    try:
        conn = get_db_connection()
        record = conn.execute("SELECT * FROM predictions WHERE id = ?", (prediction_id,)).fetchone()
        conn.close()
        
        if not record:
            return "Prediction record not found", 404
            
        # Parse record to dict
        inputs = {
            'pressure': record['pressure'],
            'dewpoint': record['dewpoint'],
            'humidity': record['humidity'],
            'cloud': record['cloud'],
            'sunshine': record['sunshine'],
            'winddirection': record['winddirection'],
            'windspeed': record['windspeed']
        }
        
        explanation = explain_prediction(inputs, record['prediction'])
        
        return render_template(
            'result.html',
            record=record,
            explanation=explanation
        )
    except Exception as e:
        return f"Error loading result page: {str(e)}", 500

@app.route('/dashboard')
def dashboard():
    try:
        conn = get_db_connection()
        
        # Calculate stats
        total = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        rain_cnt = conn.execute("SELECT COUNT(*) FROM predictions WHERE prediction = 'Rain'").fetchone()[0]
        norain_cnt = conn.execute("SELECT COUNT(*) FROM predictions WHERE prediction = 'No Rain'").fetchone()[0]
        
        avg_conf_row = conn.execute("SELECT AVG(confidence) FROM predictions").fetchone()
        avg_confidence = round(avg_conf_row[0], 1) if avg_conf_row[0] is not None else 0.0
        
        # Accuracy feedback calculations
        feedback_total = conn.execute("SELECT COUNT(*) FROM predictions WHERE actual_result IS NOT NULL").fetchone()[0]
        correct_feedback = conn.execute("SELECT COUNT(*) FROM predictions WHERE actual_result = prediction AND actual_result IS NOT NULL").fetchone()[0]
        
        feedback_accuracy = round((correct_feedback / feedback_total * 100), 1) if feedback_total > 0 else "N/A"
        
        # Get history list
        history = conn.execute("SELECT * FROM predictions ORDER BY prediction_time DESC").fetchall()
        
        conn.close()
        
        return render_template(
            'dashboard.html',
            total=total,
            rain_count=rain_cnt,
            no_rain_count=norain_cnt,
            avg_confidence=avg_confidence,
            feedback_accuracy=feedback_accuracy,
            feedback_total=feedback_total,
            history=history,
            feature_importances=feature_importances
        )
    except Exception as e:
        return f"Error rendering dashboard: {str(e)}", 500

# REST APIs for Dashboard Charts & Operations
@app.route('/api/analytics')
def api_analytics():
    try:
        conn = get_db_connection()
        
        # 1. Prediction Counts
        rain_cnt = conn.execute("SELECT COUNT(*) FROM predictions WHERE prediction = 'Rain'").fetchone()[0]
        norain_cnt = conn.execute("SELECT COUNT(*) FROM predictions WHERE prediction = 'No Rain'").fetchone()[0]
        
        # 2. Last 10 Predictions Trend
        last_10 = conn.execute("""
            SELECT prediction_time, confidence, prediction 
            FROM predictions 
            ORDER BY prediction_time DESC 
            LIMIT 10
        """).fetchall()
        
        trend_labels = []
        trend_conf = []
        trend_pred = []
        
        for r in reversed(last_10):
            # Format timestamp nicely
            dt = datetime.strptime(r['prediction_time'], '%Y-%m-%d %H:%M:%S')
            trend_labels.append(dt.strftime('%b %d, %H:%M'))
            trend_conf.append(r['confidence'])
            trend_pred.append(r['prediction'])
            
        # 3. Distribution by Confidence Ranges (50-60, 60-70, 70-80, 80-90, 90-100)
        distribution = {
            '50-60': conn.execute("SELECT COUNT(*) FROM predictions WHERE confidence >= 50 AND confidence < 60").fetchone()[0],
            '60-70': conn.execute("SELECT COUNT(*) FROM predictions WHERE confidence >= 60 AND confidence < 70").fetchone()[0],
            '70-80': conn.execute("SELECT COUNT(*) FROM predictions WHERE confidence >= 70 AND confidence < 80").fetchone()[0],
            '80-90': conn.execute("SELECT COUNT(*) FROM predictions WHERE confidence >= 80 AND confidence < 90").fetchone()[0],
            '90-100': conn.execute("SELECT COUNT(*) FROM predictions WHERE confidence >= 90 AND confidence <= 100").fetchone()[0],
        }
        
        conn.close()
        
        return jsonify({
            'success': True,
            'pie': {
                'rain': rain_cnt,
                'no_rain': norain_cnt
            },
            'trend': {
                'labels': trend_labels,
                'confidence': trend_conf,
                'prediction': trend_pred
            },
            'distribution': distribution,
            'importances': feature_importances
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/feedback/<int:prediction_id>', methods=['POST'])
def api_feedback(prediction_id):
    try:
        feedback = request.json.get('feedback') # "Rain" or "No Rain"
        if feedback not in ["Rain", "No Rain", None]:
            return jsonify({'success': False, 'error': 'Invalid feedback value'}), 400
            
        conn = get_db_connection()
        conn.execute("UPDATE predictions SET actual_result = ? WHERE id = ?", (feedback, prediction_id))
        conn.commit()
        conn.close()
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/delete/<int:prediction_id>', methods=['POST'])
def api_delete(prediction_id):
    try:
        conn = get_db_connection()
        conn.execute("DELETE FROM predictions WHERE id = ?", (prediction_id,))
        conn.commit()
        conn.close()
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

# Export history to CSV
@app.route('/export/csv')
def export_csv():
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("""
            SELECT id, prediction_time, pressure, dewpoint, humidity, cloud, sunshine, winddirection, windspeed, prediction, confidence, actual_result 
            FROM predictions 
            ORDER BY prediction_time ASC
        """)
        rows = cursor.fetchall()
        conn.close()

        # Generate CSV contents
        csv_data = "id,prediction_time,pressure,dewpoint,humidity,cloud,sunshine,winddirection,windspeed,prediction,confidence,actual_result\n"
        for r in rows:
            actual_str = r['actual_result'] if r['actual_result'] else ''
            csv_data += f"{r['id']},{r['prediction_time']},{r['pressure']},{r['dewpoint']},{r['humidity']},{r['cloud']},{r['sunshine']},{r['winddirection']},{r['windspeed']},{r['prediction']},{r['confidence']},{actual_str}\n"

        return Response(
            csv_data,
            mimetype="text/csv",
            headers={"Content-disposition": "attachment; filename=rainfall_prediction_history.csv"}
        )
    except Exception as e:
        return f"Error exporting CSV: {str(e)}", 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
