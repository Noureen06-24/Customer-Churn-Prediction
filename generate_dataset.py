import numpy as np
import pandas as pd

def create_dataset(rows=1200, seed=42):
    rng = np.random.default_rng(seed)
    gender = rng.choice(["Female", "Male"], rows)
    senior = rng.choice([0, 1], rows, p=[0.84, 0.16])
    partner = rng.choice(["Yes", "No"], rows, p=[0.48, 0.52])
    dependents = rng.choice(["Yes", "No"], rows, p=[0.30, 0.70])
    tenure = rng.integers(0, 73, rows)
    phone = rng.choice(["Yes", "No"], rows, p=[0.90, 0.10])
    internet = rng.choice(["DSL", "Fiber optic", "No"], rows, p=[0.35, 0.45, 0.20])
    contract = rng.choice(["Month-to-month", "One year", "Two year"], rows, p=[0.55, 0.25, 0.20])
    paperless = rng.choice(["Yes", "No"], rows, p=[0.60, 0.40])
    payment = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
        rows, p=[0.34, 0.18, 0.24, 0.24]
    )
    monthly = np.clip(rng.normal(70, 25, rows), 18, 125).round(2)
    total = (monthly * tenure + rng.normal(0, 70, rows)).clip(0).round(2)

    # Illustrative churn pattern for a demo dataset (not real customer records).
    logit = (
        1.0
        + 1.15 * (contract == "Month-to-month")
        - 0.9 * (contract == "Two year")
        - 0.035 * tenure
        + 0.018 * (monthly - 70)
        + 0.55 * (payment == "Electronic check")
        + 0.45 * (internet == "Fiber optic")
        + 0.35 * (senior == 1)
        - 0.35 * (partner == "Yes")
    )
    probability = 1 / (1 + np.exp(-logit))
    churn = np.where(rng.random(rows) < probability, "Yes", "No")

    df = pd.DataFrame({
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "InternetService": internet,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total,
        "Churn": churn
    })
    df.to_csv("customer_churn.csv", index=False)
    return df
    print(f"Created customer_churn.csv with {len(df)} demo records.")

if __name__ == "__main__":
    create_dataset()
