import joblib
import numpy as np
import os

def display_header():
    os.system('cls' if os.name == 'nt' else 'clear')
    print("="*50)
    print("   HEMOLINK: EMERGENCY BLOOD LOGISTICS ENGINE   ")
    print("="*50)
    print("Helping clinics prevent shortages and waste.\n")

def run_interface():
    if not os.path.exists('hemolink_v1.pkl'):
        print("System Error: Intelligence file not found. Run 'python training_core.py' first.")
        return

    model = joblib.load('hemolink_v1.pkl')
    blood_types = ["O+", "O-", "A+", "A-", "B+", "B-", "AB+", "AB-"]
    
    display_header()
    
    print("Select Blood Type Index:")
    for i, t in enumerate(blood_types):
        print(f"{i}: {t}", end="  |  ")
    print("\n")

    try:
        b_idx = int(input("Enter Index (0-7): "))
        stock = int(input("Current units in storage: "))
        usage = int(input("Average weekly units used: "))
        e_lvl = float(input("Local Emergency Risk Index (1.0 - 10.0): "))
        remote = int(input("Is this a remote/rural clinic? (1 for Yes, 0 for No): "))

        # Prepare for prediction
        features = np.array([[b_idx, stock, usage, e_lvl, remote]])
        prediction = model.predict(features)[0]
        
        # Round up because you can't order half a blood bag
        final_qty = int(np.ceil(prediction))

        print("\n" + "*"*50)
        print(f"ANALYSIS COMPLETE FOR TYPE: {blood_types[b_idx]}")
        print(f"RECOMMENDED ORDER QUANTITY: {max(0, final_qty)} Units")
        print("*"*50)
        
        if final_qty > 50:
            print("ALERT: High demand predicted. Verify storage capacity immediately.")
        elif final_qty == 0:
            print("STATUS: Stock is sufficient. Do not order to prevent expiration waste.")
        
    except Exception as e:
        print(f"\n[Input Error] Please provide valid numerical data. {e}")

if __name__ == "__main__":
    run_interface()