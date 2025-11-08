import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from data_generator import generate_customer_data
from survival_models import SurvivalAnalyzer

def run_complete_analysis():
    print("=" * 60)
    print("CUSTOMER RETENTION SURVIVAL ANALYSIS")
    print("=" * 60)
    
    # Generate data
    print("\n1. GENERATING DATA...")
    df = generate_customer_data(n_customers=1000)
    print(f"   ✓ Generated {len(df):,} customer records")
    
    # Fit model
    print("\n2. TRAINING SURVIVAL MODEL...")
    analyzer = SurvivalAnalyzer()
    analyzer.fit_cox_model(df)
    print("   ✓ Cox Proportional Hazards model trained")
    
    # Get predictions
    print("\n3. CALCULATING RISK SCORES...")
    survival_probs = analyzer.predict_survival(df, times=[30, 90, 180, 365])
    df['risk_30d'] = 1 - survival_probs.iloc[0, :]
    df['risk_segment'] = pd.cut(df['risk_30d'], bins=[0, 0.2, 0.5, 1.0], labels=['Low', 'Medium', 'High'])
    print("   ✓ Risk scores calculated for all customers")
    
    # Display key metrics
    print("\n" + "=" * 60)
    print("KEY BUSINESS METRICS")
    print("=" * 60)
    print(f"Total Customers:        {len(df):,}")
    print(f"Overall Churn Rate:     {df['event'].mean():.1%}")
    print(f"Average Retention:      {df['duration'].mean():.0f} days")
    print(f"Average Monthly Spend:  ${df['monthly_spend'].mean():.2f}")
    
    # Risk segmentation
    print(f"\nRISK SEGMENTATION:")
    risk_counts = df['risk_segment'].value_counts().sort_index()
    for segment in risk_counts.index:
        count = risk_counts[segment]
        pct = count / len(df) * 100
        print(f"  {segment} Risk:  {count:3d} customers ({pct:.1f}%)")
    
    # Feature importance
    print(f"\nFEATURE IMPORTANCE (Hazard Ratios):")
    importance = analyzer.get_feature_importance()
    for feature, row in importance.iterrows():
        hazard_ratio = row['exp(coef)']
        p_value = row['p']
        impact = "↑ INCREASES" if hazard_ratio > 1 else "↓ DECREASES"
        significance = "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else ""
        print(f"  {feature:20s}: {hazard_ratio:.3f} {impact} churn risk {significance}")
    
    # Create individual plots
    print("\n" + "=" * 60)
    print("CREATING VISUALIZATIONS")
    print("=" * 60)
    
    # 1. Survival curves
    print("\n1. Creating survival curves...")
    plt.figure(figsize=(12, 8))
    analyzer.plot_kaplan_meier(df, group_col='product_category')
    plt.title('Customer Survival Curves by Product Category', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('1_survival_curves.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("   ✓ Saved: 1_survival_curves.png")
    
    # 2. Risk distribution
    print("2. Creating risk distribution...")
    plt.figure(figsize=(10, 6))
    plt.hist(df['risk_30d'], bins=30, alpha=0.7, color='skyblue', edgecolor='black')
    plt.title('30-Day Churn Risk Distribution', fontsize=16, fontweight='bold')
    plt.xlabel('Risk Score')
    plt.ylabel('Number of Customers')
    plt.tight_layout()
    plt.savefig('2_risk_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("   ✓ Saved: 2_risk_distribution.png")
    
    # 3. Feature importance
    print("3. Creating feature importance chart...")
    plt.figure(figsize=(10, 6))
    y_pos = np.arange(len(importance))
    plt.barh(y_pos, importance['exp(coef)'], color='lightcoral', edgecolor='black')
    plt.yticks(y_pos, importance.index)
    plt.axvline(x=1, color='red', linestyle='--', alpha=0.7, linewidth=2)
    plt.title('Feature Importance (Hazard Ratios)', fontsize=16, fontweight='bold')
    plt.xlabel('Hazard Ratio')
    plt.tight_layout()
    plt.savefig('3_feature_importance.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("   ✓ Saved: 3_feature_importance.png")
    
    # 4. Customer segments
    print("4. Creating customer segmentation...")
    plt.figure(figsize=(8, 8))
    segment_counts = df['risk_segment'].value_counts()
    colors = ['lightgreen', 'orange', 'lightcoral']
    plt.pie(segment_counts.values, labels=segment_counts.index, autopct='%1.1f%%', 
            colors=colors, startangle=90)
    plt.title('Customer Risk Segmentation', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('4_customer_segments.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("   ✓ Saved: 4_customer_segments.png")
    
    # 5. Churn heatmap
    print("5. Creating churn heatmap...")
    plt.figure(figsize=(10, 6))
    churn_pivot = df.pivot_table(values='event', index='product_category', 
                                columns='acquisition_channel', aggfunc='mean')
    sns.heatmap(churn_pivot, annot=True, fmt='.2f', cmap='RdYlBu_r', 
                cbar_kws={'label': 'Churn Rate'})
    plt.title('Churn Rate by Product & Channel', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('5_churn_heatmap.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("   ✓ Saved: 5_churn_heatmap.png")
    
    # Save detailed results
    print("\n6. Saving detailed results...")
    
    # Customer analysis results
    results_df = df[['customer_id', 'age', 'monthly_spend', 'support_tickets', 
                     'product_category', 'acquisition_channel', 'duration', 
                     'event', 'risk_30d', 'risk_segment']].copy()
    results_df.to_csv('customer_analysis_results.csv', index=False)
    print("   ✓ Saved: customer_analysis_results.csv")
    
    # Summary statistics
    summary_stats = {
        'Total_Customers': len(df),
        'Churn_Rate': df['event'].mean(),
        'Avg_Retention_Days': df['duration'].mean(),
        'Avg_Monthly_Spend': df['monthly_spend'].mean(),
        'High_Risk_Customers': (df['risk_segment'] == 'High').sum(),
        'Medium_Risk_Customers': (df['risk_segment'] == 'Medium').sum(),
        'Low_Risk_Customers': (df['risk_segment'] == 'Low').sum()
    }
    
    summary_df = pd.DataFrame([summary_stats])
    summary_df.to_csv('summary_statistics.csv', index=False)
    print("   ✓ Saved: summary_statistics.csv")
    
    # High-risk customers for action
    high_risk_customers = df[df['risk_segment'] == 'High'][
        ['customer_id', 'monthly_spend', 'support_tickets', 'product_category', 'risk_30d']
    ].sort_values('risk_30d', ascending=False)
    
    high_risk_customers.to_csv('high_risk_customers.csv', index=False)
    print("   ✓ Saved: high_risk_customers.csv")
    
    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETE!")
    print("=" * 60)
    print("\nFILES CREATED:")
    print("  📊 1_survival_curves.png       - Retention curves by product")
    print("  📊 2_risk_distribution.png     - Customer risk distribution") 
    print("  📊 3_feature_importance.png    - Key churn factors")
    print("  📊 4_customer_segments.png     - Risk segmentation")
    print("  📊 5_churn_heatmap.png         - Churn by product/channel")
    print("  📄 customer_analysis_results.csv - Full customer data")
    print("  📄 summary_statistics.csv      - Key metrics")
    print("  📄 high_risk_customers.csv     - Priority customers for action")
    
    print("\n🎯 NEXT STEPS:")
    print("  1. Review high_risk_customers.csv for immediate action")
    print("  2. Use graphs for stakeholder presentation")
    print("  3. Implement retention campaigns for high-risk segment")
    
    return df, analyzer

if __name__ == "__main__":
    run_complete_analysis()