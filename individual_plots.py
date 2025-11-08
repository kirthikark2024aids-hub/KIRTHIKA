import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from data_generator import generate_customer_data
from survival_models import SurvivalAnalyzer

def setup_data():
    """Setup data and analyzer for all plots"""
    df = generate_customer_data(n_customers=1000)
    analyzer = SurvivalAnalyzer()
    analyzer.fit_cox_model(df)
    
    survival_probs = analyzer.predict_survival(df, times=[30, 90, 180, 365])
    df['risk_30d'] = 1 - survival_probs.iloc[0, :]
    df['risk_segment'] = pd.cut(df['risk_30d'], bins=[0, 0.2, 0.5, 1.0], labels=['Low', 'Medium', 'High'])
    
    return df, analyzer

def plot_survival_curves():
    """1. Survival curves by product category"""
    df, analyzer = setup_data()
    plt.figure(figsize=(12, 8))
    analyzer.plot_kaplan_meier(df, group_col='product_category')
    plt.title('Customer Survival Curves by Product Category', fontsize=16, fontweight='bold')
    plt.xlabel('Days', fontsize=14)
    plt.ylabel('Survival Probability', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('1_survival_curves.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_risk_distribution():
    """2. Risk distribution histogram"""
    df, _ = setup_data()
    plt.figure(figsize=(10, 6))
    plt.hist(df['risk_30d'], bins=30, alpha=0.7, color='skyblue', edgecolor='black')
    plt.title('30-Day Churn Risk Distribution', fontsize=16, fontweight='bold')
    plt.xlabel('Risk Score', fontsize=14)
    plt.ylabel('Number of Customers', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('2_risk_distribution.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_feature_importance():
    """3. Feature importance (hazard ratios)"""
    df, analyzer = setup_data()
    importance = analyzer.get_feature_importance()
    
    plt.figure(figsize=(10, 6))
    y_pos = np.arange(len(importance))
    plt.barh(y_pos, importance['exp(coef)'], color='lightcoral', edgecolor='black')
    plt.yticks(y_pos, importance.index, fontsize=12)
    plt.axvline(x=1, color='red', linestyle='--', alpha=0.7, linewidth=2)
    plt.title('Feature Importance (Hazard Ratios)', fontsize=16, fontweight='bold')
    plt.xlabel('Hazard Ratio', fontsize=14)
    plt.text(1.05, len(importance)-0.5, 'Baseline Risk', fontsize=10, color='red')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('3_feature_importance.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_customer_segments():
    """4. Customer risk segmentation pie chart"""
    df, _ = setup_data()
    plt.figure(figsize=(8, 8))
    segment_counts = df['risk_segment'].value_counts()
    colors = ['lightgreen', 'orange', 'lightcoral']
    plt.pie(segment_counts.values, labels=segment_counts.index, autopct='%1.1f%%', 
            colors=colors, startangle=90, textprops={'fontsize': 12})
    plt.title('Customer Risk Segmentation', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('4_customer_segments.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_churn_heatmap():
    """5. Churn rate by product and channel"""
    df, _ = setup_data()
    plt.figure(figsize=(10, 6))
    churn_pivot = df.pivot_table(values='event', index='product_category', 
                                columns='acquisition_channel', aggfunc='mean')
    sns.heatmap(churn_pivot, annot=True, fmt='.2f', cmap='RdYlBu_r', 
                cbar_kws={'label': 'Churn Rate'}, square=True)
    plt.title('Churn Rate by Product Category & Acquisition Channel', fontsize=16, fontweight='bold')
    plt.xlabel('Acquisition Channel', fontsize=14)
    plt.ylabel('Product Category', fontsize=14)
    plt.tight_layout()
    plt.savefig('5_churn_heatmap.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_spend_vs_risk():
    """6. Monthly spend vs churn risk scatter plot"""
    df, _ = setup_data()
    plt.figure(figsize=(10, 6))
    scatter = plt.scatter(df['monthly_spend'], df['risk_30d'], alpha=0.6, 
                         c=df['event'], cmap='RdYlBu_r', s=50)
    plt.xlabel('Monthly Spend ($)', fontsize=14)
    plt.ylabel('30-Day Risk Score', fontsize=14)
    plt.title('Monthly Spend vs Churn Risk', fontsize=16, fontweight='bold')
    cbar = plt.colorbar(scatter)
    cbar.set_label('Churned (1=Yes, 0=No)', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('6_spend_vs_risk.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_age_distribution():
    """7. Age distribution by risk segment"""
    df, _ = setup_data()
    plt.figure(figsize=(10, 6))
    colors = ['lightgreen', 'orange', 'lightcoral']
    for i, segment in enumerate(['Low', 'Medium', 'High']):
        if segment in df['risk_segment'].values:
            subset = df[df['risk_segment'] == segment]['age']
            plt.hist(subset, alpha=0.7, label=f'{segment} Risk', bins=20, 
                    color=colors[i], edgecolor='black')
    plt.xlabel('Age', fontsize=14)
    plt.ylabel('Number of Customers', fontsize=14)
    plt.title('Age Distribution by Risk Segment', fontsize=16, fontweight='bold')
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('7_age_distribution.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_support_tickets():
    """8. Support tickets impact on churn"""
    df, _ = setup_data()
    plt.figure(figsize=(10, 6))
    ticket_churn = df.groupby('support_tickets')['event'].mean()
    plt.bar(ticket_churn.index, ticket_churn.values, color='lightsteelblue', 
            edgecolor='black', alpha=0.8)
    plt.xlabel('Number of Support Tickets', fontsize=14)
    plt.ylabel('Churn Rate', fontsize=14)
    plt.title('Churn Rate by Support Tickets', fontsize=16, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('8_support_tickets.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_survival_matrix():
    """9. Survival probability heatmap"""
    df, analyzer = setup_data()
    plt.figure(figsize=(10, 6))
    
    times = [30, 90, 180, 365]
    categories = df['product_category'].unique()
    survival_matrix = []
    
    for category in categories:
        mask = df['product_category'] == category
        cat_probs = analyzer.predict_survival(df[mask], times=times)
        avg_probs = cat_probs.mean(axis=1)
        survival_matrix.append(avg_probs.values)
    
    sns.heatmap(survival_matrix, xticklabels=times, yticklabels=categories, 
                annot=True, fmt='.3f', cmap='RdYlGn', 
                cbar_kws={'label': 'Survival Probability'})
    plt.title('Average Survival Probability by Product Category', fontsize=16, fontweight='bold')
    plt.xlabel('Days', fontsize=14)
    plt.ylabel('Product Category', fontsize=14)
    plt.tight_layout()
    plt.savefig('9_survival_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()

def create_all_plots():
    """Create all individual plots"""
    print("Creating individual survival analysis plots...")
    
    plot_survival_curves()
    plot_risk_distribution()
    plot_feature_importance()
    plot_customer_segments()
    plot_churn_heatmap()
    plot_spend_vs_risk()
    plot_age_distribution()
    plot_support_tickets()
    plot_survival_matrix()
    
    print("All plots created and saved as PNG files!")

if __name__ == "__main__":
    create_all_plots()