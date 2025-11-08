import dash
from dash import dcc, html, Input, Output
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from data_generator import generate_customer_data
from survival_models import SurvivalAnalyzer

# Generate data and run analysis
df = generate_customer_data(n_customers=1000)
analyzer = SurvivalAnalyzer()
analyzer.fit_cox_model(df)

# Get predictions
survival_probs = analyzer.predict_survival(df, times=[30, 90, 180, 365])
df['risk_30d'] = 1 - survival_probs.iloc[0, :]
df['risk_segment'] = pd.cut(df['risk_30d'], bins=[0, 0.2, 0.5, 1.0], labels=['Low', 'Medium', 'High'])

# Initialize Dash app
app = dash.Dash(__name__)

app.layout = html.Div([
    html.H1("Customer Retention Survival Analysis Dashboard", 
            style={'textAlign': 'center', 'marginBottom': 30}),
    
    # Key metrics row
    html.Div([
        html.Div([
            html.H3(f"{len(df):,}", style={'margin': 0, 'color': '#1f77b4'}),
            html.P("Total Customers", style={'margin': 0})
        ], className='metric-box', style={'width': '23%', 'display': 'inline-block', 'textAlign': 'center', 'padding': 20, 'margin': '1%', 'backgroundColor': '#f8f9fa', 'borderRadius': 10}),
        
        html.Div([
            html.H3(f"{df['event'].mean():.1%}", style={'margin': 0, 'color': '#ff7f0e'}),
            html.P("Churn Rate", style={'margin': 0})
        ], className='metric-box', style={'width': '23%', 'display': 'inline-block', 'textAlign': 'center', 'padding': 20, 'margin': '1%', 'backgroundColor': '#f8f9fa', 'borderRadius': 10}),
        
        html.Div([
            html.H3(f"{df['duration'].mean():.0f}", style={'margin': 0, 'color': '#2ca02c'}),
            html.P("Avg Retention (Days)", style={'margin': 0})
        ], className='metric-box', style={'width': '23%', 'display': 'inline-block', 'textAlign': 'center', 'padding': 20, 'margin': '1%', 'backgroundColor': '#f8f9fa', 'borderRadius': 10}),
        
        html.Div([
            html.H3(f"${df['monthly_spend'].mean():.0f}", style={'margin': 0, 'color': '#d62728'}),
            html.P("Avg Monthly Spend", style={'margin': 0})
        ], className='metric-box', style={'width': '23%', 'display': 'inline-block', 'textAlign': 'center', 'padding': 20, 'margin': '1%', 'backgroundColor': '#f8f9fa', 'borderRadius': 10})
    ], style={'marginBottom': 30}),
    
    # Charts row 1
    html.Div([
        html.Div([
            dcc.Graph(id='survival-curve')
        ], style={'width': '50%', 'display': 'inline-block'}),
        
        html.Div([
            dcc.Graph(id='risk-distribution')
        ], style={'width': '50%', 'display': 'inline-block'})
    ]),
    
    # Charts row 2
    html.Div([
        html.Div([
            dcc.Graph(id='feature-importance')
        ], style={'width': '50%', 'display': 'inline-block'}),
        
        html.Div([
            dcc.Graph(id='segment-analysis')
        ], style={'width': '50%', 'display': 'inline-block'})
    ]),
    
    # Charts row 3
    html.Div([
        html.Div([
            dcc.Graph(id='churn-by-category')
        ], style={'width': '50%', 'display': 'inline-block'}),
        
        html.Div([
            dcc.Graph(id='survival-heatmap')
        ], style={'width': '50%', 'display': 'inline-block'})
    ])
])

@app.callback(Output('survival-curve', 'figure'), [Input('survival-curve', 'id')])
def update_survival_curve(_):
    # Create survival curve by product category
    fig = go.Figure()
    
    for category in df['product_category'].unique():
        mask = df['product_category'] == category
        category_data = df[mask].sort_values('duration')
        
        # Calculate survival function
        times = np.arange(0, category_data['duration'].max() + 1)
        survival = []
        for t in times:
            at_risk = (category_data['duration'] >= t).sum()
            survival.append(at_risk / len(category_data) if len(category_data) > 0 else 0)
        
        fig.add_trace(go.Scatter(x=times, y=survival, mode='lines', name=category, line=dict(width=3)))
    
    fig.update_layout(title='Survival Curves by Product Category', xaxis_title='Days', yaxis_title='Survival Probability', height=400)
    return fig

@app.callback(Output('risk-distribution', 'figure'), [Input('risk-distribution', 'id')])
def update_risk_distribution(_):
    fig = px.histogram(df, x='risk_30d', nbins=30, title='30-Day Churn Risk Distribution')
    fig.update_layout(xaxis_title='Churn Risk Score', yaxis_title='Count', height=400)
    return fig

@app.callback(Output('feature-importance', 'figure'), [Input('feature-importance', 'id')])
def update_feature_importance(_):
    importance = analyzer.get_feature_importance()
    if importance is not None:
        fig = px.bar(x=importance['exp(coef)'], y=importance.index, orientation='h', 
                     title='Feature Importance (Hazard Ratios)')
        fig.add_vline(x=1, line_dash="dash", line_color="red")
        fig.update_layout(xaxis_title='Hazard Ratio', yaxis_title='Features', height=400)
        return fig
    return go.Figure()

@app.callback(Output('segment-analysis', 'figure'), [Input('segment-analysis', 'id')])
def update_segment_analysis(_):
    segment_stats = df.groupby('risk_segment').agg({
        'customer_id': 'count',
        'monthly_spend': 'mean',
        'event': 'mean'
    }).reset_index()
    
    fig = px.bar(segment_stats, x='risk_segment', y='customer_id', 
                 title='Customer Count by Risk Segment')
    fig.update_layout(xaxis_title='Risk Segment', yaxis_title='Customer Count', height=400)
    return fig

@app.callback(Output('churn-by-category', 'figure'), [Input('churn-by-category', 'id')])
def update_churn_by_category(_):
    churn_stats = df.groupby(['product_category', 'acquisition_channel'])['event'].mean().reset_index()
    fig = px.bar(churn_stats, x='product_category', y='event', color='acquisition_channel',
                 title='Churn Rate by Product Category and Channel')
    fig.update_layout(xaxis_title='Product Category', yaxis_title='Churn Rate', height=400)
    return fig

@app.callback(Output('survival-heatmap', 'figure'), [Input('survival-heatmap', 'id')])
def update_survival_heatmap(_):
    # Create survival probability matrix
    times = [30, 90, 180, 365]
    categories = df['product_category'].unique()
    
    survival_matrix = []
    for category in categories:
        mask = df['product_category'] == category
        cat_probs = analyzer.predict_survival(df[mask], times=times)
        avg_probs = cat_probs.mean(axis=1)
        survival_matrix.append(avg_probs.values)
    
    fig = px.imshow(survival_matrix, x=times, y=categories, 
                    title='Average Survival Probability Heatmap',
                    color_continuous_scale='RdYlGn')
    fig.update_layout(xaxis_title='Days', yaxis_title='Product Category', height=400)
    return fig

if __name__ == '__main__':
    print("Starting Customer Retention Dashboard...")
    print("Open http://127.0.0.1:8050 in your browser")
    app.run_server(debug=True)