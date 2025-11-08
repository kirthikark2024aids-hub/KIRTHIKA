import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from data_generator import generate_customer_data
from survival_models import SurvivalAnalyzer

def create_comprehensive_plots():
    # Generate data and run analysis
    df = generate_customer_data(n_customers=1000)
    analyzer = SurvivalAnalyzer()
    analyzer.fit_cox_model(df)
    
    # Get predictions
    survival_probs = analyzer.predict_survival(df, times=[30, 90, 180, 365])
    df['risk_30d'] = 1 - survival_probs.iloc[0, :]
    df['risk_segment'] = pd.cut(df['risk_30d'], bins=[0, 0.2, 0.5, 1.0], labels=['Low', 'Medium', 'High'])
    
    # Set style
    plt.style.use('seaborn-v0_8')
    fig = plt.figure(figsize=(20, 15))
    
    # 1. Survival curves by product category
    plt.subplot(3, 3, 1)
    analyzer.plot_kaplan_meier(df, group_col='product_category')
    plt.title('Survival Curves by Product Category', fontsize=14, fontweight='bold')
    
    # 2. Risk distribution
    plt.subplot(3, 3, 2)
    plt.hist(df['risk_30d'], bins=30, alpha=0.7, color='skyblue', edgecolor='black')
    plt.title('30-Day Churn Risk Distribution', fontsize=14, fontweight='bold')
    plt.xlabel('Risk Score')
    plt.ylabel('Count')
    
    # 3. Feature importance
    plt.subplot(3, 3, 3)
    importance = analyzer.get_feature_importance()
    if importance is not None:
        y_pos = np.arange(len(importance))
        plt.barh(y_pos, importance['exp(coef)'], color='lightcoral')
        plt.yticks(y_pos, importance.index)
        plt.axvline(x=1, color='red', linestyle='--', alpha=0.7)
        plt.title('Feature Importance (Hazard Ratios)', fontsize=14, fontweight='bold')
        plt.xlabel('Hazard Ratio')
    
    # 4. Customer segments
    plt.subplot(3, 3, 4)
    segment_counts = df['risk_segment'].value_counts()
    plt.pie(segment_counts.values, labels=segment_counts.index, autopct='%1.1f%%', 
            colors=['lightgreen', 'orange', 'lightcoral'])
    plt.title('Customer Risk Segmentation', fontsize=14, fontweight='bold')
    
    # 5. Churn by product and channel
    plt.subplot(3, 3, 5)
    churn_pivot = df.pivot_table(values='event', index='product_category', 
                                columns='acquisition_channel', aggfunc='mean')
    sns.heatmap(churn_pivot, annot=True, fmt='.2f', cmap='RdYlBu_r', cbar_kws={'label': 'Churn Rate'})
    plt.title('Churn Rate by Product & Channel', fontsize=14, fontweight='bold')
    
    # 6. Monthly spend vs risk
    plt.subplot(3, 3, 6)
    plt.scatter(df['monthly_spend'], df['risk_30d'], alpha=0.6, c=df['event'], cmap='RdYlBu_r')
    plt.xlabel('Monthly Spend ($)')
    plt.ylabel('30-Day Risk Score')
    plt.title('Spend vs Churn Risk', fontsize=14, fontweight='bold')
    plt.colorbar(label='Churned')
    
    # 7. Age distribution by segment
    plt.subplot(3, 3, 7)
    for segment in df['risk_segment'].unique():
        if pd.notna(segment):
            subset = df[df['risk_segment'] == segment]['age']
            plt.hist(subset, alpha=0.6, label=f'{segment} Risk', bins=20)
    plt.xlabel('Age')
    plt.ylabel('Count')
    plt.title('Age Distribution by Risk Segment', fontsize=14, fontweight='bold')
    plt.legend()
    
    # 8. Support tickets impact
    plt.subplot(3, 3, 8)
    ticket_churn = df.groupby('support_tickets')['event'].mean()
    plt.bar(ticket_churn.index, ticket_churn.values, color='lightsteelblue', edgecolor='black')
    plt.xlabel('Support Tickets')
    plt.ylabel('Churn Rate')
    plt.title('Churn Rate by Support Tickets', fontsize=14, fontweight='bold')
    
    # 9. Survival probability matrix
    plt.subplot(3, 3, 9)
    times = [30, 90, 180, 365]
    categories = df['product_category'].unique()
    survival_matrix = []
    
    for category in categories:
        mask = df['product_category'] == category
        cat_probs = analyzer.predict_survival(df[mask], times=times)
        avg_probs = cat_probs.mean(axis=1)
        survival_matrix.append(avg_probs.values)
    
    sns.heatmap(survival_matrix, xticklabels=times, yticklabels=categories, 
                annot=True, fmt='.3f', cmap='RdYlGn', cbar_kws={'label': 'Survival Probability'})
    plt.title('Survival Probability Matrix', fontsize=14, fontweight='bold')
    plt.xlabel('Days')
    
    plt.tight_layout()
    plt.savefig('survival_analysis_dashboard.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Print summary statistics
    print("=== SURVIVAL ANALYSIS SUMMARY ===")
    print(f"Total Customers: {len(df):,}")
    print(f"Overall Churn Rate: {df['event'].mean():.2%}")
    print(f"Average Retention Time: {df['duration'].mean():.1f} days")
    print(f"Average Monthly Spend: ${df['monthly_spend'].mean():.2f}")
    
    print("\n=== RISK SEGMENTATION ===")
    risk_summary = df.groupby('risk_segment').agg({
        'customer_id': 'count',
        'monthly_spend': 'mean',
        'event': 'mean'
    }).round(3)
    print(risk_summary)
    
    return df, analyzer

if __name__ == "__main__":
    create_comprehensive_plots()