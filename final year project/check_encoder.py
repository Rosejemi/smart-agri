import joblib
import os

try:
    le = joblib.load('models/le_price_yield.pkl')
    print(f"Classes: {le.classes_}")
    print(f"Transform Low: {le.transform(['Low'])}")
except Exception as e:
    print(e)
