# 🌦️ AeroPredict – Intelligent Rainfall Prediction & Analytics Platform

AeroPredict is a full-stack Machine Learning web application that predicts rainfall using atmospheric weather parameters and provides an interactive analytics dashboard for monitoring prediction performance. The platform combines a Random Forest Classifier, Flask backend, SQLite database, Explainable AI techniques, and modern data visualizations to deliver reliable rainfall forecasting insights.

The application not only predicts whether rainfall is likely to occur but also explains the reasoning behind predictions, tracks historical results, analyzes model confidence, and provides downloadable prediction reports.

---

# 🚀 Project Highlights

### 🌧️ Intelligent Rainfall Prediction

Predicts rainfall probability using seven meteorological parameters:

* Atmospheric Pressure
* Dew Point
* Relative Humidity
* Cloud Cover
* Sunshine Duration
* Wind Direction
* Wind Speed

### 🤖 Machine Learning Powered

* Random Forest Classification Model
* Probability-Based Predictions
* Confidence Score Generation
* Feature Importance Analysis

### 🔍 Explainable AI

The system contains a custom prediction explanation engine that interprets model outputs and generates human-readable explanations based on weather conditions and learned thresholds.

### 📊 Advanced Analytics Dashboard

* Total Predictions
* Rain vs No Rain Analysis
* Average Prediction Confidence
* Feedback-Based Accuracy Tracking
* Confidence Trend Analysis
* Feature Importance Visualization

### 🗄️ Historical Prediction Storage

Every prediction is stored in a SQLite database for future analysis and performance monitoring.

### 📥 CSV Export Functionality

Users can export complete prediction history into CSV format for reporting and analysis.

### 🎨 Modern User Experience

* Dark Glassmorphism Design
* Responsive Layout
* Interactive Sliders
* Animated Confidence Gauges
* Particle Background Effects
* Dynamic Charts using Chart.js

---

# 🏗️ System Architecture

```mermaid
graph TD

A[User Inputs Weather Parameters]
B[Flask Web Application]
C[Random Forest Model]
D[Prediction Result]
E[Confidence Score]
F[Explanation Engine]
G[(SQLite Database)]
H[Analytics Dashboard]
I[Chart.js Visualizations]
J[CSV Export Service]

A --> B
B --> C
C --> D
C --> E
B --> F

D --> G
E --> G
F --> G

G --> H
H --> I

G --> J
```

---

# 📁 Project Structure

```text
AeroPredict/
│
├── database/
│   └── rainfall.db
│
├── model/
│   └── rainfall_prediction_model.pkl
│
├── static/
│   ├── css/
│   │   └── style.css
│   │
│   └── images/
│       └── weather.jpg
│
├── templates/
│   ├── base.html
│   ├── home.html
│   ├── predict.html
│   ├── result.html
│   └── dashboard.html
│
├── app.py
├── requirements.txt
├── Procfile
├── render.yaml
└── README.md
```

---

# ⚙️ Core Application Workflow

### Step 1

User enters weather parameters through the prediction interface.

### Step 2

Flask validates the inputs and prepares the feature vector.

### Step 3

The Random Forest model predicts:

* Rain / No Rain
* Prediction Confidence

The prediction is performed using Scikit-Learn's `predict()` and `predict_proba()` methods.

### Step 4

The Explainable AI engine generates understandable reasoning for the prediction.

### Step 5

Results are stored inside SQLite.

### Step 6

Dashboard analytics and visualizations are automatically updated.

---

# 🤖 Machine Learning Model

## Algorithm

**Random Forest Classifier**

### Why Random Forest?

* Handles nonlinear weather relationships effectively.
* Robust against overfitting.
* Produces probability estimates.
* Supports feature importance extraction.
* Performs well on structured tabular datasets.

### Model Inputs

| Feature        | Description                |
| -------------- | -------------------------- |
| Pressure       | Atmospheric Pressure (hPa) |
| Dew Point      | Condensation Temperature   |
| Humidity       | Relative Humidity (%)      |
| Cloud Cover    | Cloud Percentage (%)       |
| Sunshine       | Sunshine Duration (Hours)  |
| Wind Direction | Wind Direction (Degrees)   |
| Wind Speed     | Wind Speed (km/h)          |

### Model Output

| Output  | Meaning             |
| ------- | ------------------- |
| Rain    | Rainfall Likely     |
| No Rain | Rainfall Not Likely |

---

# 📊 Dashboard Analytics

The Analytics Dashboard provides:

### Prediction Statistics

* Total Predictions
* Rain Predictions
* No Rain Predictions

### Confidence Analytics

* Average Confidence
* Confidence Distribution
* Confidence Trend Over Time

### Feedback Monitoring

The application allows users to submit actual weather outcomes and automatically calculates real-world prediction accuracy.

### Feature Importance Analysis

Feature importance values are extracted directly from the trained Random Forest model and visualized on the dashboard.

---

# 🗃️ Database Design

The application uses SQLite for persistent storage.

### Predictions Table

| Column          | Description           |
| --------------- | --------------------- |
| id              | Prediction Identifier |
| pressure        | Atmospheric Pressure  |
| dewpoint        | Dew Point Temperature |
| humidity        | Relative Humidity     |
| cloud           | Cloud Cover           |
| sunshine        | Sunshine Duration     |
| winddirection   | Wind Direction        |
| windspeed       | Wind Speed            |
| prediction      | Rain / No Rain        |
| confidence      | Prediction Confidence |
| actual_result   | User Feedback         |
| prediction_time | Timestamp             |

Database schema is automatically created during application startup.

---

# 📷 Application Screenshots

## Home Page

Add:

```text
screenshots/home.png
```

## Prediction Interface

Add:

```text
screenshots/predict.png
```

## Prediction Result

Add:

```text
screenshots/result.png
```

Add:

```text
screenshots/result_.png
```
## Analytics Dashboard

Add:

```text
screenshots/dashboard.png
```

---

# 🛠️ Technology Stack

## Backend

* Flask
* Python

## Machine Learning

* Scikit-Learn
* Random Forest
* Pandas
* NumPy

## Database

* SQLite

## Frontend

* HTML5
* CSS3
* JavaScript

## Visualization

* Chart.js

#

---

# ⚡ Installation Guide

## Clone Repository

```bash
git clone https://github.com/Navya-Sree-Bandreddy/AeroPredict-A-Rainfall-Prediction-and-Analytics-System.git

cd AeroPredict-A-Rainfall-Prediction-and-Analytics-System
```

## Create Virtual Environment

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

### Linux/macOS

```bash
python3 -m venv venv
source venv/bin/activate
```

## Install Dependencies

```bash
pip install -r requirements.txt
```

## Run Application

```bash
python app.py
```

## Open Browser

```text
http://127.0.0.1:5000
```

---


---

# 🚀 Future Enhancements

### Weather API Integration

* OpenWeatherMap
* WeatherStack

### Deep Learning Forecasting

* LSTM Networks
* GRU Networks

### Smart Notifications

* Email Alerts
* SMS Alerts

### User Authentication

* Login System
* User Profiles

### Continuous Learning

* Automatic Model Retraining
* Feedback-Based Improvement

### Mobile Application

* Android App
* iOS App

---

### Key Contributions

* Built an end-to-end rainfall prediction system using Random Forest Machine Learning.
* Developed Flask backend APIs and SQLite database integration.
* Designed an Explainable AI engine for transparent prediction reasoning.
* Implemented real-time analytics dashboards with Chart.js.

---

# 👩‍💻 Author

**Navya Sree Bandreddy**

GitHub:
https://github.com/Navya-Sree-Bandreddy

Project Repository:
https://github.com/Navya-Sree-Bandreddy/AeroPredict-A-Rainfall-Prediction-and-Analytics-System

---



---

**AeroPredict — Predicting Tomorrow's Rain with Machine Learning 🌧️**
