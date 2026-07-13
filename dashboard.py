# dashboard.py
import os
import sys
import warnings
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import get_data_dir, get_models_dir

warnings.filterwarnings('ignore')

# Page Configuration
st.set_page_config(
    page_title="🇮🇳 Indian Military Intelligence Dashboard",
    page_icon="🇮🇳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
    }
    .stMetric {
        background: linear-gradient(135deg, #1a1a2e, #16213e);
        padding: 15px;
        border-radius: 10px;
        border-left: 4px solid #ff9933;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
    }
    .indian-flag {
        background: linear-gradient(to right, #ff9933 33%, #ffffff 33%, #ffffff 66%, #138808 66%);
        padding: 3px;
        border-radius: 5px;
        margin: 10px 0;
    }
    </style>
""", unsafe_allow_html=True)

# Indian Flag
st.markdown('<div class="indian-flag"></div>', unsafe_allow_html=True)

# Title
st.title("🇮🇳 Indian Military Operations Intelligence Dashboard")
st.markdown("### 🛡️ Real-time Threat Assessment & Operational Analytics")

# Load Data
@st.cache_data
def load_data():
    try:
        data_path = os.path.join(get_data_dir(), 'india_processed.csv')
        df = pd.read_csv(data_path)
        return df
    except Exception:
        st.error("❌ Data not found! Please run data_processor.py first.")
        return pd.DataFrame()

# Load Models
@st.cache_resource
def load_models():
    try:
        models_dir = get_models_dir()
        threat_model = joblib.load(os.path.join(models_dir, 'threat_model.pkl'))
        scaler = joblib.load(os.path.join(models_dir, 'threat_scaler.pkl'))
        return threat_model, scaler
    except Exception:
        return None, None

def main():
    # Load data and models
    df = load_data()
    if df.empty:
        st.warning("⚠️ No data found. Please run the data pipeline first.")
        st.code("""
        # Run these commands in order:
        python data_downloader.py
        python data_processor.py
        python ml_models.py
        streamlit run dashboard.py
        """)
        st.stop()
    
    threat_model, scaler = load_models()
    
    # Sidebar Controls
    with st.sidebar:
        st.header("🎛️ Controls")
        st.markdown("---")
        
        # Year filter
        years = sorted(df['iyear'].unique())
        year_range = st.select_slider(
            "📅 Year Range",
            options=years,
            value=(years[0], years[-1])
        )
        df_filtered = df[(df['iyear'] >= year_range[0]) & (df['iyear'] <= year_range[1])]
        
        # Region filter
        regions = ['All'] + sorted(df['region'].unique().tolist())
        selected_region = st.selectbox("📍 Region", regions)
        if selected_region != 'All':
            df_filtered = df_filtered[df_filtered['region'] == selected_region]
        
        # Threat level filter
        threat_levels = st.multiselect(
            "🚨 Threat Level",
            options=[1, 2, 3, 4, 5],
            default=[1, 2, 3, 4, 5]
        )
        if threat_levels:
            df_filtered = df_filtered[df_filtered['threat_level'].isin(threat_levels)]
        
        st.markdown("---")
        st.caption(f"📊 Displaying {len(df_filtered):,} incidents")
        
        # Quick Stats
        st.markdown("### 📈 Quick Stats")
        total_fatalities = int(df_filtered['nkill'].sum())
        avg_threat = df_filtered['threat_level'].mean()
        st.metric("Total Fatalities", f"{total_fatalities:,}")
        st.metric("Avg Threat Level", f"{avg_threat:.1f}/5")
    
    # KPI Cards
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Incidents", f"{len(df_filtered):,}")
    with col2:
        st.metric("Total Fatalities", f"{int(df_filtered['nkill'].sum()):,}")
    with col3:
        st.metric("Total Wounded", f"{int(df_filtered['nwound'].sum()):,}")
    with col4:
        avg_threat = df_filtered['threat_level'].mean()
        st.metric("Avg Threat Level", f"{avg_threat:.1f}/5")
    
    # Main Charts
    col5, col6 = st.columns(2)
    
    with col5:
        st.subheader("📈 Threat Trends Over Time")
        yearly = df_filtered.groupby('iyear').agg({
            'nkill': 'sum',
            'threat_level': 'count'
        }).reset_index()
        yearly.columns = ['year', 'fatalities', 'incidents']
        
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        
        fig.add_trace(go.Bar(x=yearly['year'], y=yearly['incidents'], 
                            name="Incidents", marker_color='#ff9933'),
                     secondary_y=False)
        fig.add_trace(go.Scatter(x=yearly['year'], y=yearly['fatalities'], 
                                name="Fatalities", line=dict(color='#138808', width=3)),
                     secondary_y=True)
        
        fig.update_layout(height=350, hovermode='x unified')
        st.plotly_chart(fig, use_container_width=True)
    
    with col6:
        st.subheader("📍 Regional Threat Map")
        if 'latitude' in df_filtered.columns and 'longitude' in df_filtered.columns:
            df_map = df_filtered.dropna(subset=['latitude', 'longitude'])
            if not df_map.empty:
                fig = px.density_mapbox(
                    df_map,
                    lat='latitude', lon='longitude',
                    z='threat_score',
                    radius=10, zoom=3,
                    center={"lat": 22.5, "lon": 82.0},
                    mapbox_style="open-street-map",
                    title="Incident Density Map"
                )
                fig.update_layout(height=350)
                st.plotly_chart(fig, use_container_width=True)
    
    # ML Prediction
    col7, col8 = st.columns(2)
    
    with col7:
        st.subheader("🤖 Threat Prediction")
        if threat_model and scaler:
            col_a, col_b = st.columns(2)
            with col_a:
                nkill = st.number_input("Fatalities", 0, 100, 2)
                nwound = st.number_input("Wounded", 0, 100, 5)
            with col_b:
                region = st.selectbox("Region", df['region'].unique())
                year = st.number_input("Year", 2010, 2024, 2024)
            
            if st.button("🔮 Predict Threat", type="primary"):
                # Get region threat index
                region_threat = df[df['region'] == region]['region_threat_index'].mean()
                
                features = [[nkill, nwound, region_threat, 50, 50, year]]
                features_scaled = scaler.transform(features)
                prediction = threat_model.predict(features_scaled)[0]
                
                threat_color = "🟢" if prediction <= 2 else "🟡" if prediction <= 4 else "🔴"
                st.markdown(f"""
                ### 🎯 Prediction Result
                - **Threat Level:** {threat_color} {prediction}/5
                - **Severity:** {'High' if prediction >= 4 else 'Medium' if prediction >= 3 else 'Low'}
                - **Priority:** {'Critical' if prediction >= 4 else 'Monitor'}
                """)
    
    with col8:
        st.subheader("📊 Attack Analysis")
        if 'attack_category' in df_filtered.columns:
            attack_counts = df_filtered['attack_category'].value_counts()
            fig = px.pie(values=attack_counts.values, names=attack_counts.index, 
                        title="Attack Types")
            st.plotly_chart(fig, use_container_width=True)
    
    # Data Table
    with st.expander("📋 View Detailed Data", expanded=False):
        st.dataframe(
            df_filtered[['iyear', 'region', 'attack_category', 'target_category', 
                        'nkill', 'nwound', 'threat_level']].head(100),
            use_container_width=True
        )
    
    # Footer
    st.markdown("---")
    col_f1, col_f2, col_f3 = st.columns(3)
    col_f1.caption("🇮🇳 Data Source: India Conflict Database")
    col_f2.caption(f"📊 Total Records: {len(df_filtered):,}")
    col_f3.caption(f"🔄 Updated: {datetime.now().strftime('%d-%m-%Y %H:%M')}")

if __name__ == "__main__":
    main()