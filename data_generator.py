import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def generate_customer_data(n_customers=1000, seed=42):
    """Generate synthetic customer data for survival analysis"""
    np.random.seed(seed)
    
    # Customer features
    data = {
        'customer_id': range(1, n_customers + 1),
        'age': np.random.normal(35, 12, n_customers).astype(int),
        'monthly_spend': np.random.lognormal(4, 0.8, n_customers),
        'support_tickets': np.random.poisson(2, n_customers),
        'product_category': np.random.choice(['Basic', 'Premium', 'Enterprise'], n_customers, p=[0.5, 0.3, 0.2]),
        'acquisition_channel': np.random.choice(['Online', 'Referral', 'Direct'], n_customers, p=[0.4, 0.3, 0.3])
    }
    
    df = pd.DataFrame(data)
    
    # Create survival times based on features
    hazard_base = 0.01
    hazard_multiplier = (
        1 + (df['age'] - 35) * 0.001 +
        (df['monthly_spend'] - df['monthly_spend'].mean()) * -0.0001 +
        df['support_tickets'] * 0.05 +
        (df['product_category'] == 'Basic').astype(int) * 0.3 +
        (df['acquisition_channel'] == 'Online').astype(int) * 0.2
    )
    
    # Generate survival times (days until churn)
    survival_times = np.random.exponential(1 / (hazard_base * hazard_multiplier))
    
    # Observation period (365 days)
    observation_period = 365
    df['duration'] = np.minimum(survival_times, observation_period)
    df['event'] = (survival_times <= observation_period).astype(int)  # 1 = churned, 0 = censored
    
    return df

if __name__ == "__main__":
    data = generate_customer_data()
    data.to_csv('customer_data.csv', index=False)
    print(f"Generated {len(data)} customer records")
    print(f"Churn rate: {data['event'].mean():.2%}")