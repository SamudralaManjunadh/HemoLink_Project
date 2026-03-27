# HemoLink: Predictive Blood Supply Chain Engine

###  The Problem
Blood banks often face a "double-edged sword": rare blood types expire due to overstocking, or patients face life-threatening delays due to understocking. HemoLink uses Machine Learning to provide a data-driven "Order Recommendation" to balance supply and demand.

### Setup & Execution
1. **Install Requirements:**
   `pip install -r requirements.txt`

2. **Generate the Intelligence (Training):**
   `python training_core.py`
   *This creates the 'hemolink_v1.pkl' model file.*

3. **Run the Prediction Tool (CLI):**
   `python app_cli.py`

###  AIML Implementation
- **Algorithm:** Gradient Boosting Regressor.
- **Features:** Blood Type, Current Stock, Historical Usage, Emergency Risk Index, and Clinic Location.
- **Logic:** The model predicts the exact unit count required for the upcoming week to ensure zero waste.

### Tech Stack
- Python 3.x
- Scikit-learn, Pandas, Numpy, Joblib