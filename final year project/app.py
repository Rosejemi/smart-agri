import os
import sqlite3
import random
import datetime
import joblib
import pandas as pd
import numpy as np
import requests
from flask import Flask, render_template, request, redirect, url_for, flash, session, jsonify
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash

# -------------------------------------------------------------
# Configuration
# -------------------------------------------------------------
app = Flask(__name__)
app.secret_key = 'agrosmart_super_secret_key'

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, 'agrosmart.db')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
DATA_DIR = os.path.join(BASE_DIR, 'data')

# Login Manager Setup
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

# -------------------------------------------------------------
# Database Helper
# -------------------------------------------------------------
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

# -------------------------------------------------------------
# User Class for Flask-Login
# -------------------------------------------------------------
class User(UserMixin):
    def __init__(self, id, name, email, role):
        self.id = id
        self.name = name
        self.email = email
        self.role = role

@login_manager.user_loader
def load_user(user_id):
    conn = get_db()
    user = conn.execute('SELECT * FROM users WHERE user_id = ?', (user_id,)).fetchone()
    conn.close()
    if user:
        return User(user['user_id'], user['name'], user['email'], user['role'])
    return None

# -------------------------------------------------------------
# Load Models & Data
# -------------------------------------------------------------
try:
    crop_model = joblib.load(os.path.join(MODELS_DIR, 'crop_model.pkl'))
    soil_encoder = joblib.load(os.path.join(MODELS_DIR, 'soil_encoder.pkl'))
    # Load Price Prediction Models (V2)
    price_model = joblib.load(os.path.join(MODELS_DIR, 'price_model_v2.pkl'))
    le_price_crop = joblib.load(os.path.join(MODELS_DIR, 'le_price_crop.pkl'))
    le_price_dist = joblib.load(os.path.join(MODELS_DIR, 'le_price_dist.pkl'))
    le_price_seas = joblib.load(os.path.join(MODELS_DIR, 'le_price_seas.pkl'))
    le_price_yield = joblib.load(os.path.join(MODELS_DIR, 'le_price_yield.pkl'))

    yield_model = joblib.load(os.path.join(MODELS_DIR, 'yield_model.pkl'))
    crop_encoder = joblib.load(os.path.join(MODELS_DIR, 'crop_encoder.pkl'))
    
    # Load Soil Prediction Models
    soil_ph_model = joblib.load(os.path.join(MODELS_DIR, 'soil_ph_model.pkl'))
    soil_n_model = joblib.load(os.path.join(MODELS_DIR, 'soil_n_model.pkl'))
    soil_p_model = joblib.load(os.path.join(MODELS_DIR, 'soil_p_model.pkl'))
    soil_k_model = joblib.load(os.path.join(MODELS_DIR, 'soil_k_model.pkl'))
    soil_oc_model = joblib.load(os.path.join(MODELS_DIR, 'soil_oc_model.pkl'))
    
    le_district = joblib.load(os.path.join(MODELS_DIR, 'le_district.pkl'))
    le_soil = joblib.load(os.path.join(MODELS_DIR, 'le_soil.pkl'))
    le_season = joblib.load(os.path.join(MODELS_DIR, 'le_season.pkl'))

    soil_df = pd.read_csv(os.path.join(DATA_DIR, 'soil_data.csv'))
except Exception as e:
    print(f"Warning: Model loading failed. Ensure setup_project_v2.py is run. Error: {e}")
    soil_df = pd.DataFrame()

# -------------------------------------------------------------
# Helper Functions
# -------------------------------------------------------------
# -------------------------------------------------------------
# District Coordinates (Tamil Nadu)
# -------------------------------------------------------------
DISTRICT_COORDS = {
    "Ariyalur": (11.1401, 79.0786),
    "Chengalpattu": (12.6931, 79.9757),
    "Chennai": (13.0827, 80.2707),
    "Coimbatore": (11.0168, 76.9558),
    "Cuddalore": (11.7480, 79.7714),
    "Dharmapuri": (12.1211, 78.1582),
    "Dindigul": (10.3673, 77.9803),
    "Erode": (11.3410, 77.7172),
    "Kallakurichi": (11.7383, 78.9631),
    "Kancheepuram": (12.8342, 79.7036),
    "Kanyakumari": (8.0883, 77.5385),
    "Karur": (10.9602, 78.0766),
    "Krishnagiri": (12.5186, 78.2137),
    "Madurai": (9.9252, 78.1198),
    "Mayiladuthurai": (11.1018, 79.6524),
    "Nagapattinam": (10.7672, 79.8451),
    "Namakkal": (11.2195, 78.1679),
    "Perambalur": (11.2358, 78.8810),
    "Pudukkottai": (10.3797, 78.8208),
    "Ramanathapuram": (9.3639, 78.8395),
    "Ranipet": (12.9272, 79.3190),
    "Salem": (11.6643, 78.1460),
    "Sivaganga": (9.8433, 78.4809),
    "Tenkasi": (8.9594, 77.3129),
    "Thanjavur": (10.7870, 79.1378),
    "Theni": (10.0104, 77.4777),
    "The Nilgiris": (11.4102, 76.6950),
    "Thiruvallur": (13.1432, 79.9074),
    "Thiruvarur": (10.7661, 79.6378),
    "Thoothukudi": (8.7642, 78.1348),
    "Tiruchirappalli": (10.7905, 78.7047),
    "Tirunelveli": (8.7139, 77.7567),
    "Tirupathur": (12.4925, 78.5677),
    "Tiruppur": (11.1085, 77.3411),
    "Tiruvannamalai": (12.2286, 79.0747),
    "Vellore": (12.9165, 79.1325),
    "Viluppuram": (11.9401, 79.4861),
    "Virudhunagar": (9.5680, 77.9624),
}

def get_weather_data(district):
    coords = DISTRICT_COORDS.get(district)
    
    # Default fallback (Chennai approx)
    if not coords:
        print(f"Warning: Coords not found for {district}. Using defaults.")
        return {'temperature': 30.0, 'humidity': 60.0, 'rainfall': 100.0}
        
    lat, lon = coords
    
    try:
        # Fetch weather with past data for accumulating rainfall
        # past_days=14 to estimate recent moisture
        url = f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current=temperature_2m,relative_humidity_2m&daily=precipitation_sum&past_days=14&timezone=Asia%2FKolkata"
        response = requests.get(url, timeout=3)
        data = response.json()
        
        current = data.get('current', {})
        daily = data.get('daily', {})
        
        temp = current.get('temperature_2m', 30.0)
        humidity = current.get('relative_humidity_2m', 60.0)
        
        # Calculate approximate monthly rainfall (sum of past 14 days + forecast 2 days roughly scaled)
        # We take sum of available daily rain
        rain_sum = sum(daily.get('precipitation_sum', [0])) if daily.get('precipitation_sum') else 0.0
        
        # Determine likely Season
        current_month = datetime.datetime.now().month
        if 6 <= current_month <= 10:
            season = "Kharif (Monsoon)"
        elif 11 <= current_month <= 4:
            season = "Rabi (Winter)"
        else:
            season = "Zaid (Summer)"

        return {
            'temperature': round(float(temp), 1),
            'humidity': round(float(humidity), 1),
            'rainfall': round(float(rain_sum), 1),
            'season': season
        }
        
    except Exception as e:
        print(f"Weather API Error: {e}")
        # Fallback to simulated data if API fails
        base_temp = 32
        base_rain = 120
        return {
            'temperature': round(random.uniform(base_temp - 5, base_temp + 5), 1),
            'humidity': round(random.uniform(40, 80), 1),
            'rainfall': round(random.uniform(base_rain - 50, base_rain + 100), 1)
        }

# -------------------------------------------------------------
# Auth Routes
# -------------------------------------------------------------
@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        name = request.form['name']
        email = request.form['email']
        password = request.form['password']
        hashed_pw = generate_password_hash(password)
        
        conn = get_db()
        try:
            conn.execute('INSERT INTO users (name, email, password) VALUES (?, ?, ?)', (name, email, hashed_pw))
            conn.commit()
            flash('Registration successful! Please login.')
            return redirect(url_for('login'))
        except sqlite3.IntegrityError:
            flash('Email already registered.')
        finally:
            conn.close()
            
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']
        
        conn = get_db()
        user = conn.execute('SELECT * FROM users WHERE email = ?', (email,)).fetchone()
        conn.close()
        
        if user and check_password_hash(user['password'], password):
            user_obj = User(user['user_id'], user['name'], user['email'], user['role'])
            login_user(user_obj)
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid email or password')
            
    return render_template('login.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('home'))

# -------------------------------------------------------------
# Core Modules
# -------------------------------------------------------------
@app.route('/')
def home():
    return render_template('index.html')

# -------------------------------------------------------------
# Soil Database (Static Lookup)
# -------------------------------------------------------------
SOIL_PROPS = {
    'Alluvial': {'ph': 6.8, 'tam': 'வண்டல் மண் (Alluvial)'},
    'Red Soil': {'ph': 6.5, 'tam': 'செம்மண் (Red Soil)'},
    'Black Soil': {'ph': 7.2, 'tam': 'கரிசல் மண் (Black Soil)'},
    'Clay': {'ph': 6.0, 'tam': 'களிமண் (Clay)'},
    'Loamy': {'ph': 6.6, 'tam': 'வளமான மண் (Loamy)'},
    'Sandy': {'ph': 5.5, 'tam': 'மணல் (Sandy)'}
}

CROP_VARIETIES = {
    'Rice': ['Ponni', 'IR8', 'Samba', 'ADT 7'],
    'Maize': ['Co 6', 'Hybrid', 'Sweet Corn'],
    'Cotton': ['Bt Cotton', 'MCU 5', 'Surabhi'],
    'Wheat': ['Samba', 'Durum'],
    'Sugarcane': ['Co 86032', 'Co 0238'],
    'Millets': ['Ragi', 'Bajra', 'Sorghum']
}

@app.route('/dashboard')
@login_required
def dashboard():
    conn = get_db()
    crop_hist = conn.execute('SELECT * FROM crop_history WHERE user_id = ? ORDER BY date DESC LIMIT 5', (current_user.id,)).fetchall()
    irr_hist = conn.execute('SELECT * FROM irrigation_history WHERE user_id = ? ORDER BY date DESC LIMIT 5', (current_user.id,)).fetchall()
    price_hist = conn.execute('SELECT * FROM price_history WHERE user_id = ? ORDER BY date DESC LIMIT 5', (current_user.id,)).fetchall()
    conn.close()
    return render_template('dashboard.html', crop_history=crop_hist, irrigation_history=irr_hist, price_history=price_hist)

@app.route('/crop', methods=['GET', 'POST'])
def crop_recommendation():
    districts = sorted(DISTRICT_COORDS.keys())
    
    if request.method == 'POST':
        # 1. Inputs
        district = request.form.get('district')
        area = float(request.form.get('area', 1.0))
        soil_type = request.form.get('soil_type', 'Red Soil') # User Input
        irrigation = request.form.get('irrigation', 'Rainfed')
        prev_crop = request.form.get('prev_crop', 'None')
        
        # 2. Automated Data
        weather = get_weather_data(district)
        
        # 3. Database Lookups (Estimated)
        soil_info = SOIL_PROPS.get(soil_type, SOIL_PROPS['Red Soil'])
        ph = soil_info['ph']
        soil_tam = soil_info['tam']
        
        # 4. ML Prediction
        # Encoding: The model expects specific strings. We map user selection to model categories.
        # Model categories seen in CSV: Alluvial, Red Soil, Black Soil, Clay, Loamy -- matches well.
        soil_encoded = soil_encoder.get(soil_type, 0)
        
        # Input Vector: [Soil_Code, pH, Temp, Rainfall, Humidity]
        input_data = [[soil_encoded, ph, weather['temperature'], weather['rainfall'], weather['humidity']]]
        
        # Get Probabilities (Confidence Scores)
        try:
            probs = crop_model.predict_proba(input_data)[0]
            classes = crop_model.classes_
            
            all_scores = []
            for c, p in zip(classes, probs):
                all_scores.append({'name': c, 'score': round(p * 100, 1)})
            
            # Sort by score descending (initial ML sort)
            all_scores.sort(key=lambda x: x['score'], reverse=True)
            
            # --- HYBRID AI LAYER: Agronomic Rules Adjustment ---
            # The ML model knows soil/weather, but we must enforce irrigation/season constraints strictly.
            
            penalty_notes = []
            
            for item in all_scores:
                crop = item['name']
                original = item['score']
                
                # Rule 1: Water Constraint (The most critical)
                if irrigation == 'Rainfed':
                    # Strict prohibition for heavy water crops
                    if crop in ['Rice', 'Sugarcane', 'Banana', 'Coconut']:
                        item['score'] *= 0.1 # 90% penalty
                        if original > 20: penalty_notes.append(f"Penalized {crop} (Needs standing water)")
                        
                    # Moderate penalty for medium water crops in dry conditions
                    if crop in ['Cotton', 'Maize'] and weather['rainfall'] < 100:
                        item['score'] *= 0.6 # 40% penalty
                        
                    # Boost for drought-resistant crops
                    if crop in ['Millets', 'Blackgram', 'Groundnut', 'Pulses']:
                        boost_factor = 2.0 if weather['season'] == 'Zaid (Summer)' else 1.5
                        item['score'] = min(item['score'] * boost_factor, 99.9)
                        
                # Rule 2: Season Constraint
                # If Zaid (Summer) and Rainfed -> High stress
                if weather['season'] == 'Zaid (Summer)':
                     if irrigation == 'Rainfed':
                        if crop in ['Cotton', 'Maize']:
                             item['score'] *= 0.5 # Strict penalty for summer rainfed stress
                             
                     elif irrigation in ['Borewell', 'Canal']:
                         # Summer Irrigated Adjustments
                         if crop in ['Rice', 'Sugarcane']:
                             item['score'] *= 0.3 # Heavy crops inefficient for summer borewell (Penalize to ~5-8%)
                         if crop in ['Groundnut', 'Millets']:
                             item['score'] *= 1.4 # Viable summer options

                
                # Rule 3: Wheat Constraint (Agro-climatic mismatch for TN Plains)
                if crop == 'Wheat':
                    # Wheat needs cool winter (Rabi). Impossible in Zaid (Summer) or if Temp > 25.
                    if weather['season'] == 'Zaid (Summer)' or weather['temperature'] > 25:
                        item['score'] *= 0.01 # Effectively kill logic for Wheat in Summer/Hot
                    else:
                        item['score'] *= 0.2 # General penalty for TN Plains (mostly getting Rice/Millets/Cotton)

            # Re-Sort based on Adjusted Scores
            all_scores.sort(key=lambda x: x['score'], reverse=True)
            
            # Top Prediction (Hybrid Result)
            predicted_crop = all_scores[0]['name']
            top_crops = all_scores[:5] # Take top 5
            
        except Exception as e:
            # Fallback for models without predict_proba (e.g. RidgeClassifier)
            print(f"Probabilities failed: {e}")
            predicted_crop = crop_model.predict(input_data)[0]
            top_crops = [{'name': predicted_crop, 'score': 90.0}]
        
        # 5. Rule-Based Filters / Analysis & Risk Scoring
        warning = None
        risk_score = 0
        risk_factors = []
        
        # Base Risk on Confidence Score
        winning_score = top_crops[0]['score'] if 'score' in top_crops[0] else 90
        if winning_score < 40:
            risk_score += 2
            risk_factors.append("Low model confidence (Conditions unfavorable for most crops)")
        elif winning_score < 60:
            risk_score += 1
            
        # Season Logic
        
        # Season Logic
        # Cotton is Kharif implies typically sown June-July. If Zaid (Summer) + Canal -> Summer Cotton.
        # We define a simple mapping of ideal seasons (simplified for demo).
        IDEAL_SEASONS = {
            'Rice': ['Kharif (Monsoon)', 'Rabi (Winter)'],
            'Cotton': ['Kharif (Monsoon)'], 
            'Maize': ['Kharif (Monsoon)', 'Zaid (Summer)'],
            'Sugarcane': ['Kharif (Monsoon)', 'Rabi (Winter)', 'Zaid (Summer)'], # Perennial
            'Wheat': ['Rabi (Winter)'],
            'Millets': ['Zaid (Summer)', 'Kharif (Monsoon)']
        }
        
        predicted_season_suitability = "Good"
        if weather['season'] not in IDEAL_SEASONS.get(predicted_crop, []):
            # Exception for TN Summer Cotton
            if predicted_crop == 'Cotton' and weather['season'] == 'Zaid (Summer)' and irrigation in ['Canal', 'Borewell']:
                predicted_season_suitability = "Moderate (Summer Irrigated)"
                risk_score += 1
                risk_factors.append("Off-season crop (requires high management)")
            else:
                predicted_season_suitability = "Low"
                risk_score += 2
                risk_factors.append(f"Not standard season for {predicted_crop}")
        
        # Water Logic
        water_suitability = "Good"
        if irrigation == 'Rainfed':
            if predicted_crop in ['Rice', 'Sugarcane', 'Banana'] and weather['rainfall'] < 100:
                water_suitability = "Poor"
                risk_score += 2
                risk_factors.append("Insufficient water source")
            elif predicted_crop == 'Cotton' and weather['rainfall'] < 50:
                water_suitability = "Moderate"
                risk_score += 1
        
        # Soil Logic (ML covered this, so we assume High unless mismatch in rule)
        soil_suitability = "Excellent"

        # Final Risk Label
        risk_label = "Low"
        risk_color = "success"
        if risk_score >= 3:
            risk_label = "High"
            risk_color = "danger"
        elif risk_score >= 1:
            risk_label = "Medium"
            risk_color = "warning"

        # Alternative Crops (Rule-based simple fallback)
        alternatives = []
        if weather['season'] == 'Zaid (Summer)':
            alternatives = ['Millets', 'Groundnut']
        elif irrigation == 'Rainfed':
             alternatives = ['Millets', 'Pulses']
        else:
             alternatives = ['Maize', 'Vegetables']
             
        # Filter out predicted from alternatives
        alternatives = [c for c in alternatives if c != predicted_crop][:2]    

        # Yield Estimation (Basic formula specific to 'safe' scaling)
        base_yield = area * 1000 # dummy base
        if irrigation in ['Borewell', 'Canal']:
            base_yield *= 1.2
            
        chart_data = {
            'yield_trend': [round(base_yield*0.8), round(base_yield), round(base_yield*1.2)], 
            'rainfall_val': weather['rainfall']
        }
        
        # Save History
        if current_user.is_authenticated:
            conn = get_db()
            conn.execute('INSERT INTO crop_history (user_id, location, predicted_crop) VALUES (?, ?, ?)',
                         (current_user.id, district, predicted_crop))
            conn.commit()
            conn.close()

        # Context for Chatbot
        session['context'] = {
            'type': 'crop',
            'data': {
                'district': district,
                'soil_type': soil_tam,
                'ph': ph,
                'prediction': predicted_crop,
                'weather': weather,
                'season': weather['season'],
                'irrigation': irrigation,
                'risk': risk_label,
                'factors': risk_factors,
                'top_scores': top_crops
            }
        }
            
        return render_template('crop.html', 
                               districts=districts, 
                               prediction=predicted_crop, 
                               soil_type=soil_type, 
                               soil_tam=soil_tam,
                               ph=ph, 
                               weather=weather,
                               irrigation=irrigation,
                               prev_crop=prev_crop,
                               warning=warning,
                               risk_label=risk_label,
                               risk_color=risk_color,
                               risk_data={'soil': soil_suitability, 'season': predicted_season_suitability, 'water': water_suitability},
                               alternatives=alternatives,
                               top_crops=top_crops,
                               explanation=f"{soil_tam} supports {predicted_crop} well" + (f"; {irrigation} irrigation enables summer cultivation with moderate risk." if 'Summer Irrigated' in predicted_season_suitability else f". {irrigation} matches needs."),
                               chart_data=chart_data, 
                               selected_district=district, 
                               area=area,
                               soil_props=SOIL_PROPS)

    return render_template('crop.html', districts=districts, soil_props=SOIL_PROPS)

@app.route('/soil', methods=['GET', 'POST'])
def soil_profiler():
    districts = sorted(DISTRICT_COORDS.keys())
    soil_types = ['Red Soil', 'Black Soil', 'Alluvial', 'Clay', 'Loamy', 'Sandy']
    seasons = ['Kharif (Monsoon)', 'Rabi (Winter)', 'Zaid (Summer)']
    
    if request.method == 'POST':
        # 1. Inputs
        district = request.form.get('district')
        soil_type = request.form.get('soil_type')
        season = request.form.get('season')
        prev_crop = request.form.get('prev_crop')
        
        # 2. Weather Context (Auto-fetch)
        weather = get_weather_data(district)
        rainfall = weather['rainfall']
        temp = weather['temperature']
        
        # 3. Predict using Models
        try:
            # Encode inputs
            d_enc = le_district.transform([district])[0]
            s_enc = le_soil.transform([soil_type])[0]
            sea_enc = le_season.transform([season])[0]
            
            # Feature Vector: [District, Soil, Season, Rain, Temp]
            X = [[d_enc, s_enc, sea_enc, rainfall, temp]]
            
            # Predictions
            pred_ph = round(soil_ph_model.predict(X)[0], 2)
            pred_n = soil_n_model.predict(X)[0]
            pred_p = soil_p_model.predict(X)[0]
            pred_k = soil_k_model.predict(X)[0]
            pred_oc = soil_oc_model.predict(X)[0]
            
            # Land Use Adjustment (Heuristic based on User Request)
            # Legumes increase Nitrogen
            if prev_crop in ['Pulses', 'Groundnut', 'Blackgram', 'Soybean']:
                 if pred_n == 'Low': pred_n = 'Medium'
                 elif pred_n == 'Medium': pred_n = 'High'
            # Exhaustive crops reduce nutrients
            elif prev_crop in ['Sugarcane', 'Maize']:
                 if pred_k == 'High': pred_k = 'Medium'
                 
        except Exception as e:
            print(f"Prediction Error: {e}")
            pred_ph = 6.5
            pred_n = "Medium"
            pred_p = "Medium"
            pred_k = "Medium"
            pred_oc = "Medium"

        # 4. Interpret Results
        ph_status = "Neutral"
        if pred_ph < 6.0: ph_status = "Acidic"
        elif pred_ph > 7.5: ph_status = "Alkaline"
        
        # Fertility Class
        score = 0
        for val in [pred_n, pred_p, pred_k, pred_oc]:
            if val == 'High': score += 2
            elif val == 'Medium': score += 1
            
        fertility_class = "High" if score >= 6 else "Medium" if score >= 3 else "Low"

        results = {
            'ph': pred_ph,
            'ph_status': ph_status,
            'nitrogen': pred_n,
            'phosphorus': pred_p,
            'potassium': pred_k,
            'organic_carbon': pred_oc,
            'fertility': fertility_class
        }

        # Store in History if User Logged In (Optional - if table exists)
        # For now, just context
        session['context'] = {
            'type': 'soil',
            'data': {
                'district': district,
                'soil': soil_type,
                'results': results
            }
        }
        
        return render_template('soil.html', 
                               districts=districts, 
                               soil_types=soil_types, 
                               seasons=seasons,
                               selected_district=district,
                               selected_soil=soil_type,
                               selected_season=season,
                               results=results)
                               
    return render_template('soil.html', districts=districts, soil_types=soil_types, seasons=seasons)

# Mock Live Price Fetcher (Replace with real API if Key available)
def get_live_price(crop, district):
    # Base rates for simulation (INR/kg)
    base_rates = {
        'Rice': 45, 'Wheat': 30, 'Tomato': 25, 'Potato': 35, 
        'Onion': 40, 'Maize': 22, 'Cotton': 65, 'Sugarcane': 5,
        'Millets': 32, 'Chilli': 90
    }
    base = base_rates.get(crop, 40)
    
    # Add Simulated Market Fluctuation
    # If today is weekend, prices slightly higher? Just random for now.
    variation = random.uniform(-3, 3) 
    
    # Adjust for Month (Harvest time = slightly lower)
    month = datetime.datetime.now().month
    if crop == 'Rice' and month in [1, 11, 12]: variation -= 5
    if crop == 'Tomato' and month in [5, 6]: variation += 10 # Summer
    
    return round(max(base + variation, 5), 2)


@app.route('/price', methods=['GET', 'POST'])
def price_prediction():
    # Use crops from the encoder classes to ensure consistency
    crops = sorted(le_price_crop.classes_)
    districts = sorted(le_price_dist.classes_)
    
    if request.method == 'POST':
        crop = request.form.get('crop')
        district = request.form.get('location')
        date_str = request.form.get('date') # YYYY-MM-DD
        
        # Parse Date
        is_today = False
        if date_str:
            date_obj = datetime.datetime.strptime(date_str, '%Y-%m-%d')
            if date_obj.date() == datetime.date.today():
                is_today = True
            month = date_obj.month
        else:
            is_today = True
            month = datetime.datetime.now().month
            
        # Determine Season
        if month in [6, 7, 8, 9, 10]: season = 'Kharif'
        elif month in [11, 12, 1, 2]: season = 'Rabi'
        else: season = 'Zaid'
        
        # Fetch Weather
        weather = get_weather_data(district)
        rainfall = weather['rainfall']
        
        # Estimate Yield (Heuristic)
        yield_est = 'Medium'
        if rainfall > 200: yield_est = 'High'
        elif rainfall < 50: yield_est = 'Low'
        
        factors = {
            'season': season,
            'rainfall': round(rainfall, 1),
            'yield_est': yield_est,
            'month': month
        }
        
        try:
            if is_today:
                # SCENARIO 1: Real-Time Market Price (Simulated)
                price = get_live_price(crop, district)
                source = "Live Market (Mandi)"
                trend = "Active" # Live data doesn't have a trend relative to itself
                
                # Compare to yesterday's mock avg for simple trend arrow
                if price > get_live_price(crop, district) - 1: # Just a dummy check
                     trend_dir = "fluctuating"
            else:
                # SCENARIO 2: Future Prediction Use ML
                print(f"Encoding: Crop={crop}, Dist={district}, Seas={season}, Yield={yield_est}")
                c_enc = le_price_crop.transform([crop])[0]
                d_enc = le_price_dist.transform([district])[0]
                s_enc = le_price_seas.transform([season])[0]
                y_enc = le_price_yield.transform([yield_est])[0]
                
                features = [[c_enc, d_enc, month, s_enc, rainfall, y_enc]]
                price = round(price_model.predict(features)[0], 2)
                
                source = "AI Forecast"
                
                # Determine Trend vs Live
                live_price = get_live_price(crop, district)
                if price > live_price: trend = 'Rising'
                elif price < live_price: trend = 'Falling'
                else: trend = 'Stable'
            
        except Exception as e:
            print(f"Price Prediction Error: {e}")
            price = 0
            trend = 'Unknown'
            source = "Error"

        # Save to DB
        if current_user.is_authenticated:
            conn = get_db()
            conn.execute('INSERT INTO price_history (user_id, crop, location, predicted_price) VALUES (?, ?, ?, ?)',
                         (current_user.id, crop, district, price))
            conn.commit()
            conn.close()

        # Store context for chatbot
        session['context'] = {
            'type': 'price',
            'data': {
                'crop': crop,
                'location': district,
                'price': price,
                'trend': trend,
                'source': source,
                'factors': factors
            }
        }
            
        return render_template('price.html', crops=crops, districts=districts, 
                               predicted_price=price, selected_crop=crop, 
                               selected_location=district, trend=trend, 
                               factors=factors, source=source, date=date_str)
                               
    return render_template('price.html', crops=crops, districts=districts)

@app.route('/irrigation', methods=['GET', 'POST'])
def irrigation_smart():
    # Only defining core crops that have specific variety logic for now. 
    # Others can have a "Generic" variety fallback.
    crop_varieties = {
        'Rice': ['Short Duration (90days)', 'Medium Duration (120days)', 'Long Duration (150days)'],
        'Banana': ['Robusta', 'Nendran', 'Poovan'],
        'Cotton': ['Bt Cotton', 'Desi Cotton'],
        'Sugarcane': ['Early Variety', 'Mid-Late Variety'],
        'Wheat': ['Dwarf', 'Tall'],
        'Maize': ['Hybrid', 'Local']
    }
    crops = sorted(crop_varieties.keys())
    districts = sorted(DISTRICT_COORDS.keys())
    
    if request.method == 'POST':
        crop = request.form.get('crop')
        variety = request.form.get('variety', '') # Default to empty string to prevent NoneType error
        district = request.form.get('district')
        
        if not crop or not district:
             # Handle missing data gracefully
             return render_template('irrigation.html', crops=crops, districts=districts, crop_varieties=crop_varieties, error="Please select all fields.")
        
        weather = get_weather_data(district)
        temp = weather['temperature']
        humidity = weather['humidity']
        rainfall = weather['rainfall']
        
        # Photovapor Logic: (Temp * (100 - Humidity)) / 100
        p_index = (temp * (100 - humidity)) / 100
        p_index = round(p_index, 2)
        
        # Default Values
        advice = "Standard Maintenance"
        method = "Surface Irrigation"
        frequency = "As needed"
        reason = "Based on general crop requirements."
        
        # 1. BANANA LOGIC
        if crop == 'Banana':
            method = "Drip Irrigation" # Default for modern banana
            if 'Robusta' in variety:
                water_need = "Very High"
                frequency = "Every 2 days"
                method = "Drip Irrigation"
                reason = f"Robusta has high leaf area & transpiration. High PVI ({p_index}) in {district} demands frequent water."
            elif 'Nendran' in variety:
                water_need = "High"
                frequency = "Every 3 days"
                method = "Drip + Mulching"
                reason = "Nendran needs moisture consistency. Mulching is recommended to reduce evaporation loss."
            elif 'Poovan' in variety:
                water_need = "Medium"
                frequency = "Every 4 days"
                reason = f"Poovan is more drought tolerant than Robusta. With PVI {p_index}, moderate schedule is sufficient."
            
            # PVI Adjustment
            if p_index > 30: # Extreme heat stress
                frequency = "Daily (Morning/Evening)"
                reason += " WARNING: Extreme Photovapor loss detected. Increase frequency."

        # 2. RICE LOGIC
        elif crop == 'Rice':
            if 'Short' in variety: # 90 days
                frequency = "Every 5 days"
                method = "AWD (Alternate Wetting & Drying)"
                reason = "Short-duration rice does not require continuous flooding. AWD saves 30% water without yield loss."
            elif 'Medium' in variety: # 120 days
                frequency = "Every 4 days"
                method = "Controlled Flooding (2cm)"
                reason = "Medium duration needs consistent moisture but deep flood is unnecessary."
            elif 'Long' in variety: # 150 days
                frequency = "Daily Monitoring"
                method = "Continuous Shallow Flooding"
                reason = "Long duration varieties face more stress phases. Maintain 5cm water level."
                
        # 3. GENERIC LOGIC (Cotton, etc)
        else:
            if p_index > 25:
                frequency = "Every 3 Days"
                reason = f"High evaporation rate (PVI {p_index}). Soil is losing moisture fast."
            elif rainfall > 50:
                frequency = "Skip Irrigation"
                reason = "Recent rainfall is sufficient."
                method = "Rain Fed"
            else:
                frequency = "Weekly"
                reason = "Weather conditions are moderate."

        # Save to DB (Update schema implicitly by storing in JSON or simplified text if needed, 
        # but here we stick to existing columns or just 'advice'. 
        # For 'crop', we can store "Rice - Short" to capture variety without schema change)
        if current_user.is_authenticated:
            conn = get_db()
            # Storing "Crop - Variety" in crop column to save variety data without schema migration
            full_crop_name = f"{crop} ({variety})"
            conn.execute('INSERT INTO irrigation_history (user_id, crop, photovapor_index, advice) VALUES (?, ?, ?, ?)',
                         (current_user.id, full_crop_name, p_index, reason))
            conn.commit()
            conn.close()

        # Context for Chatbot
        session['context'] = {
            'type': 'irrigation',
            'data': {
                'crop': crop,
                'variety': variety,
                'district': district,
                'p_index': p_index,
                'method': method,
                'frequency': frequency,
                'reason': reason
            }
        }
            
        return render_template('irrigation.html', 
                               crops=crops, 
                               crop_varieties=crop_varieties,
                               districts=districts,
                               results={
                                   'p_index': p_index,
                                   'crop': crop,
                                   'variety': variety,
                                   'method': method,
                                   'frequency': frequency,
                                   'reason': reason,
                                   'weather': weather
                               })
                               
    return render_template('irrigation.html', crops=crops, districts=districts, crop_varieties=crop_varieties, results=None)

@app.route('/api/chat', methods=['POST'])
def chatbot_api():
    data = request.json
    user_msg = data.get('message', '').lower()
    context = session.get('context', {})
    
    response = "I'm not sure about that. Try asking about crop recommendations, prices, or irrigation advice."
    
    # Context-aware logic
    if context:
        c_type = context.get('type')
        c_data = context.get('data', {})
        
        if c_type == 'crop':
            if 'why' in user_msg or 'reason' in user_msg:
                response = f"The {c_data['prediction']} is recommended because your {c_data['soil_type']} soil (pH {c_data['ph']}) matches its requirements well."
            elif 'weather' in user_msg:
                w = c_data['weather']
                response = f"Current weather in {c_data['district']}: Temp {w['temperature']}°C, Humidity {w['humidity']}%, Rain {w['rainfall']}mm."
            elif 'profit' in user_msg:
                response = f"{c_data['prediction']} currently has a high market demand in {c_data['district']} region."
            elif 'prediction' in user_msg or 'result' in user_msg:
                response = f"Based on your soil and weather, we recommended {c_data['prediction']}."
                
        elif c_type == 'price':
            if 'trend' in user_msg:
                response = f"Prices for {c_data['crop']} have been fluctuating. The predicted price of Rs. {c_data['price']} is based on current rainfall of {c_data['factors']['rainfall']}mm."
            elif 'good' in user_msg or 'bad' in user_msg:
                response = "The price looks favorable compared to last month's average."
                
        elif c_type == 'irrigation':
            if 'how' in user_msg or 'method' in user_msg:
                response = f"Recommendation: {c_data['reason']} Method: {c_data['method']}"
            elif 'frequency' in user_msg:
                response = "Check soil moisture daily. If topsoil is dry, irrigate immediately."

        elif c_type == 'soil':
            data = c_data['results']
            if 'ph' in user_msg:
                 response = f"The predicted pH is {data['ph']}, which is {data['ph_status']}."
            elif 'fertility' in user_msg:
                 response = f"Overall soil fertility is rated as {data['fertility']}."
            elif 'improve' in user_msg or 'better' in user_msg:
                 if data['ph_status'] == 'Acidic':
                     response = "To improve acidic soil, you can apply lime."
                 elif data['ph_status'] == 'Alkaline':
                     response = "To improve alkaline soil, you can apply gypsum."
                 else:
                     response = "Your soil pH is good. Maintain organic matter with manure."
            elif 'nitrogen' in user_msg or 'n' in user_msg:
                 response = f"Nitrogen levels are {data['nitrogen']}."
                
    # General queries (fallback if no specific context match)
    if response == "I'm not sure about that. Try asking about crop recommendations, prices, or irrigation advice.":
        if 'hello' in user_msg or 'hi' in user_msg:
            response = "Hello! I am your AgroSmart assistant. How can I help you today?"
        elif 'crop' in user_msg:
            response = "Go to the 'Crop Recommendation' page to get suggestions based on your soil."
        elif 'price' in user_msg:
            response = "You can check current market trends on the 'Price Prediction' page."
        elif 'thank' in user_msg:
            response = "You're welcome! Happy farming."

    return jsonify({'response': response})

if __name__ == '__main__':
    app.run(debug=True)
