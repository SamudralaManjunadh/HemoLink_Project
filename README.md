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
here are some more details about the project
HemoLink: Predictive Blood Supply Chain and Logistics Engine
Project Overview
HemoLink is a machine learning solution designed to address a critical challenge in healthcare logistics: blood supply management. In many medical facilities, overstocking leads to the expiration of life-saving blood units, while understocking can cause preventable delays during emergencies.

This project utilizes a Gradient Boosting Regressor to predict the optimal weekly order quantity for various blood types. It achieves this by analyzing current inventory levels, historical usage data, and regional emergency risk factors.

Environment Setup and Requirements
To run this project, you will need Python 3.8 or higher installed on your system.

1. Clone the Repository
Open your terminal and run the following commands:
git clone (https://github.com/SamudralaManjunadh/HemoLink_Project.git)
cd HemoLink-AIML

2. Install Dependencies
This project requires pandas, scikit-learn, joblib, and numpy. You can install them all at once using the requirements file:
pip install -r requirements.txt

Execution Instructions
This project follows a standard training-then-prediction workflow. Please execute the scripts in the following order:

Step 1: Train the AI Model
Run the training script to generate the synthetic dataset, train the model, and save the intelligence as a local file.
python training_core.py

Note: Once successful, you will see a success message and a new file named 'hemolink_v1.pkl' will appear in your directory.

Step 2: Run the Prediction Tool
Once the model is trained, you can use the main interface to get order recommendations.
python app_cli.py

Usage: Simply follow the prompts in the terminal to enter the blood type, current stock, average usage, and risk levels.

Technical Implementation Details
Algorithm: Gradient Boosting Regressor (Scikit-Learn).

Dataset: 2,500 simulated clinical records incorporating emergency indices and clinic location weightage.

Model Persistence: Joblib is used for serialized model storage to allow for rapid inference without retraining.

Error Handling: The CLI includes input validation to ensure the system remains stable even if incorrect data is entered.

Project Structure
training_core.py: Contains the data generation and model training logic.

app_cli.py: The interactive command-line interface for the user.

requirements.txt: List of necessary Python libraries.

README.md: Project documentation and setup guide.
