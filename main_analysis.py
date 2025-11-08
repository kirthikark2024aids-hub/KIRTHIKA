import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from data_generator import generate_customer_data
from survival_models import SurvivalAnalyzer

def main():
    print("=== Customer Retention Survival Analysis ===\n")
    
    # Generate or load data
    print("1. Generating customer data...")
    df = generate_customer_data(n_customers=1000)
    print(f"   Generated {len(df)} customers")
    print(f"   Churn rate: {df['event'].mean():.2%}")
    print(f"   Average retention time: {df['duration'].mean():.1f} days\n")
    
    # Initialize analyzer
    analyzer = SurvivalAnalyzer()
    
    # Fit Cox model
    print("2. Fitting Cox Proportional Hazards model...")
    cox_model = analyzer.fit_cox_model(df)
    print("   Model fitted successfully\n")
    
    # Display feature importance
    print("3. Feature Importance (Hazard Ratios):")
    importance = analyzer.get_feature_importance()
    if importance is not None:
        print(importance.round(4))
    print()
    
    # Predict survival for sample customers
    print("4. Survival Predictions for Sample Customers:")
    sample_customers = df.head(5)
    survival_probs = analyzer.predict_survival(sample_customers, times=[30, 90, 180, 365])
    
    for i, customer_id in enumerate(sample_customers['customer_id']):
        print(f"   Customer {customer_id}:")
        for j, time in enumerate([30, 90, 180, 365]):
            prob = survival_probs.iloc[j, i]
            print(f"     {time} days: {prob:.3f} retention probability")
        print()
    
    # Plot survival curves
    print("5. Generating survival plots...")
    
    # Overall survival curve
    fig1 = analyzer.plot_kaplan_meier(df)
    plt.savefig('overall_survival_curve.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Survival by product category
    fig2 = analyzer.plot_kaplan_meier(df, group_col='product_category')
    plt.savefig('survival_by_product.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("   Plots saved: overall_survival_curve.png, survival_by_product.png\n")
    
    # Risk segmentation
    print("6. Customer Risk Segmentation:")
    survival_30d = analyzer.predict_survival(df, times=[30])
    df['risk_score'] = 1 - survival_30d.iloc[0, :]  # Higher score = higher churn risk
    
    # Create risk segments
    df['risk_segment'] = pd.cut(df['risk_score'], 
                               bins=[0, 0.2, 0.5, 1.0], 
                               labels=['Low Risk', 'Medium Risk', 'High Risk'])
    
    risk_summary = df.groupby('risk_segment').agg({
        'customer_id': 'count',
        'monthly_spend': 'mean',
        'event': 'mean'
    }).round(3)
    risk_summary.columns = ['Count', 'Avg Monthly Spend', 'Actual Churn Rate']
    print(risk_summary)
    print()
    
    # Save results
    df.to_csv('customer_analysis_results.csv', index=False)
    print("7. Results saved to customer_analysis_results.csv")
    
    print("\n=== Analysis Complete ===")

if __name__ == "__main__":
    main()