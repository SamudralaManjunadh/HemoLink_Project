import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import joblib

def create_healthcare_dataset(entries=2500):
    """Simulating 2.5k instances of hospital blood bank records."""
    np.random.seed(7)
    
    # Features: Blood Type (Encoded), Current Units, Avg Weekly Use, 
    # Emergency Index (1-10), Remote Area (0 or 1)
    data = {
        'blood_type_code': np.random.randint(0, 8, entries), # 8 types
        'current_stock': np.random.randint(5, 100, entries),
        'avg_weekly_demand': np.random.randint(10, 80, entries),
        'emergency_index': np.random.uniform(1, 10, entries),
        'is_remote_clinic': np.random.randint(0, 2, entries)
    }
    
    df = pd.DataFrame(data)

    # Logic: Required = (Weekly Demand * 1.2) + (Emergency * 5) - Current Stock
    # If the result is negative, order 0.
    def calculate_order(row):
        needed = (row['avg_weekly_demand'] * 1.25) + (row['emergency_index'] * 4) 
        if row['is_remote_clinic'] == 1: needed += 10 # Buffer for transport delay
        final_order = max(0, int(needed - row['current_stock']))
        return final_order

    df['recommended_order'] = df.apply(calculate_order, axis=1)
    return df

def train_hemolink():
    print("[LOG] Extracting Healthcare Logistics Data...")
    df = create_healthcare_dataset()
    
    X = df.drop('recommended_order', axis=1)
    y = df['recommended_order']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=7)
    
    # Using Gradient Boosting for precision in resource allocation
    brain = GradientBoostingRegressor(n_estimators=200, learning_rate=0.1, max_depth=5)
    brain.fit(X_train, y_train)
    
    error = mean_absolute_error(y_test, brain.predict(X_test))
    print(f"[SUCCESS] HemoLink Engine Ready. Mean Error Rate: {error:.2f} units.")
    
    joblib.dump(brain, 'hemolink_v1.pkl')

if __name__ == "__main__":
    train_hemolink()