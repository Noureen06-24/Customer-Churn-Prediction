CUSTOMER CHURN PREDICTION - RUN INSTRUCTIONS (Windows)

1. Install Python 3.10 or newer.
2. Open Command Prompt in this project folder.
3. Create a virtual environment:
   python -m venv venv
4. Activate it:
   venv\Scripts\activate
5. Install dependencies:
   pip install -r requirements.txt
6. Generate the demo dataset:
   python generate_dataset.py
7. Train and save the machine learning model:
   python train_model.py
8. Start the web application:
   streamlit run app.py

The browser will open the Customer Churn Prediction dashboard.

IMPORTANT:
- This starter project generates synthetic demo records. It is not a real telecom customer dataset.
- For a stronger portfolio project, replace customer_churn.csv with a genuine, appropriately licensed dataset such as the IBM Telco Customer Churn dataset, keeping the expected feature columns consistent.
- Accuracy depends on the dataset and train/test split. Do not claim a fixed accuracy before running the model.
- The prediction is a decision-support estimate, not a guarantee that a customer will leave.
