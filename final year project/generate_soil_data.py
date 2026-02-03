import pandas as pd
import numpy as np
import random

# Define constants
DISTRICTS = [
    "Ariyalur", "Chengalpattu", "Chennai", "Coimbatore", "Cuddalore", "Dharmapuri", 
    "Dindigul", "Erode", "Kallakurichi", "Kancheepuram", "Kanyakumari", "Karur", 
    "Krishnagiri", "Madurai", "Mayiladuthurai", "Nagapattinam", "Namakkal", 
    "Perambalur", "Pudukkottai", "Ramanathapuram", "Ranipet", "Salem", "Sivaganga", 
    "Tenkasi", "Thanjavur", "Theni", "The Nilgiris", "Thiruvallur", "Thiruvarur", 
    "Thoothukudi", "Tiruchirappalli", "Tirunelveli", "Tirupathur", "Tiruppur", 
    "Tiruvannamalai", "Vellore", "Viluppuram", "Virudhunagar"
]

SOIL_TYPES = ['Red Soil', 'Black Soil', 'Alluvial', 'Clay', 'Loamy', 'Sandy']

SEASONS = ['Kharif (Monsoon)', 'Rabi (Winter)', 'Zaid (Summer)']

# Rules for synthetic generation
# Black Soil: High fertility, nutrient rich
# Red Soil: Iron rich, often acidic, needs N, P
# Alluvial: Very fertile, neutral pH
# Sandy: Low nutrient, acidic/neutral
# Clay: High retention, often alkaline/neutral

def generate_record(district):
    soil_type = random.choice(SOIL_TYPES)
    season = random.choice(SEASONS)
    
    # Base pH
    if soil_type == 'Red Soil':
        ph = random.uniform(5.5, 7.0)
    elif soil_type == 'Black Soil':
        ph = random.uniform(6.5, 8.5)
    elif soil_type == 'Alluvial':
        ph = random.uniform(6.0, 8.0)
    elif soil_type == 'Clay':
        ph = random.uniform(7.0, 8.5)
    elif soil_type == 'Sandy':
        ph = random.uniform(5.0, 7.0)
    else: # Loamy
        ph = random.uniform(6.0, 7.5)
        
    # N, P, K Status (0: Low, 1: Medium, 2: High)
    # Influenced by Soil Type and Season
    
    # Nitrogen
    if soil_type in ['Alluvial', 'Loamy']:
        n_val = np.random.choice(['Medium', 'High'], p=[0.4, 0.6])
    elif soil_type == 'Black Soil':
        n_val = np.random.choice(['Low', 'Medium'], p=[0.6, 0.4]) # Black soil often low in N
    else:
        n_val = np.random.choice(['Low', 'Medium'], p=[0.7, 0.3])
        
    # Phosphorus
    if soil_type in ['Black Soil', 'Alluvial']:
        p_val = np.random.choice(['Medium', 'High'], p=[0.5, 0.5])
    elif soil_type == 'Red Soil':
        p_val = np.random.choice(['Low', 'Medium'], p=[0.7, 0.3]) # Red soil fixes P
    else:
        p_val = np.random.choice(['Low', 'Medium'], p=[0.6, 0.4])
        
    # Potassium
    if soil_type in ['Black Soil', 'Clay']:
        k_val = np.random.choice(['High', 'Medium'], p=[0.8, 0.2])
    elif soil_type == 'Red Soil':
        k_val = np.random.choice(['Medium', 'High'], p=[0.6, 0.4])
    else:
        k_val = np.random.choice(['Low', 'Medium'], p=[0.5, 0.5])
        
    # Organic Carbon (correlated with N)
    oc_val = 'High' if n_val == 'High' else 'Medium' if n_val == 'Medium' else 'Low'
    
    # Rainfall & Temp (Simulated based on season/district roughly)
    if season == 'Kharif (Monsoon)':
        rainfall = random.uniform(300, 1000)
        temp = random.uniform(25, 35)
    elif season == 'Rabi (Winter)':
        rainfall = random.uniform(50, 200)
        temp = random.uniform(20, 30)
    else:
        rainfall = random.uniform(0, 100)
        temp = random.uniform(30, 40)
        
    return {
        'District': district,
        'Soil_Type': soil_type,
        'Season': season,
        'Rainfall': round(rainfall, 1),
        'Temperature': round(temp, 1),
        'pH': round(ph, 2),
        'Nitrogen': n_val,
        'Phosphorus': p_val,
        'Potassium': k_val,
        'Organic_Carbon': oc_val
    }

# Generate 2000 records
data = [generate_record(random.choice(DISTRICTS)) for _ in range(2000)]
df = pd.DataFrame(data)

df.to_csv('d:/final year project/data/soil_analysis_data.csv', index=False)
print("Soil Analysis Data Generated Successfully!")
