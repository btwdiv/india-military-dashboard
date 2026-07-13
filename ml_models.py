# ml_models.py
import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, mean_absolute_error
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import get_data_dir, get_models_dir

warnings.filterwarnings('ignore')


class IndiaMLTrainer:
    def __init__(self):
        self.df = None
        self.models = {}
        self.scalers = {}
        self.encoders = {}
        self.models_dir = get_models_dir()
        self.data_dir = get_data_dir()
        
    def load_data(self):
        """Load processed India data"""
        try:
            data_path = os.path.join(self.data_dir, 'india_processed.csv')
            self.df = pd.read_csv(data_path)
            print(f"📊 Loaded {len(self.df):,} processed records")
            return self.df
        except FileNotFoundError:
            print("❌ Please run data_processor.py first!")
            return None
    
    def train_threat_prediction(self):
        """Train threat level prediction model"""
        print("\n🎯 Training Threat Prediction Model...")
        
        df = self.df.dropna(subset=['threat_level'])
        
        # Features for India-specific prediction
        features = [
            'nkill', 'nwound',
            'region_threat_index', 
            'group_activity_normalized',
            'military_relevance',
            'iyear'
        ]
        
        # Keep only available features
        features = [f for f in features if f in df.columns]
        X = df[features].fillna(0)
        y = df['threat_level']
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42
        )
        
        # Random Forest
        model = RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_split=5,
            random_state=42,
            class_weight='balanced',
            n_jobs=-1
        )
        model.fit(X_train, y_train)
        
        # Evaluate
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"✅ Threat Model Accuracy: {accuracy:.2%}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, zero_division=0))
        
        # Cross-validation
        cv_scores = cross_val_score(model, X_scaled, y, cv=5)
        print(f"Cross-validation: {cv_scores.mean():.2%} (+/- {cv_scores.std()*2:.2%})")
        
        # Feature importance
        feature_importance = pd.DataFrame({
            'feature': features,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        print("\nFeature Importance:")
        print(feature_importance)
        
        # Save model
        joblib.dump(model, os.path.join(self.models_dir, 'threat_model.pkl'))
        joblib.dump(scaler, os.path.join(self.models_dir, 'threat_scaler.pkl'))
        
        self.models['threat'] = model
        self.scalers['threat'] = scaler
        
        return model
    
    def train_severity_prediction(self):
        """Predict attack severity"""
        print("\n🎯 Training Severity Prediction Model...")
        
        df = self.df.dropna(subset=['severity'])
        
        # Encode severity
        le = LabelEncoder()
        y = le.fit_transform(df['severity'])
        
        # Features
        features = ['threat_score', 'military_relevance', 'nkill', 'nwound']
        features = [f for f in features if f in df.columns]
        X = df[features].fillna(0)
        
        # Scale
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Train
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42
        )
        
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        
        accuracy = model.score(X_test, y_test)
        print(f"✅ Severity Model Accuracy: {accuracy:.2%}")
        
        # Save
        joblib.dump(model, os.path.join(self.models_dir, 'severity_model.pkl'))
        joblib.dump(scaler, os.path.join(self.models_dir, 'severity_scaler.pkl'))
        joblib.dump(le, os.path.join(self.models_dir, 'severity_encoder.pkl'))
        
        self.models['severity'] = model
        self.scalers['severity'] = scaler
        self.encoders['severity'] = le
        
        return model
    
    def train_casualty_prediction(self):
        """Predict number of casualties"""
        print("\n🎯 Training Casualty Prediction Model...")
        
        df = self.df.dropna(subset=['nkill'])
        
        # Features
        features = ['threat_score', 'region_threat_index', 'military_relevance']
        features = [f for f in features if f in df.columns]
        X = df[features].fillna(0)
        y = df['nkill'].fillna(0)
        
        # Scale
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Train Gradient Boosting
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42
        )
        
        model = GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.1,
            random_state=42
        )
        model.fit(X_train, y_train)
        
        # Evaluate
        y_pred = model.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)
        print(f"✅ Casualty Model MAE: {mae:.2f} fatalities")
        
        # Save
        joblib.dump(model, os.path.join(self.models_dir, 'casualty_model.pkl'))
        joblib.dump(scaler, os.path.join(self.models_dir, 'casualty_scaler.pkl'))
        
        self.models['casualty'] = model
        self.scalers['casualty'] = scaler
        
        return model
    
    def train_region_clustering(self):
        """Group regions by threat patterns"""
        print("\n🎯 Training Region Clustering Model...")
        
        # Aggregate by region
        region_features = self.df.groupby('region').agg({
            'threat_score': 'mean',
            'nkill': 'sum',
            'nwound': 'sum',
            'military_relevance': 'mean'
        }).fillna(0)
        
        # Scale
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(region_features)
        
        # KMeans
        kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(X_scaled)
        
        # Add clusters back
        region_features['cluster'] = clusters
        
        print(f"✅ Created {len(set(clusters))} region clusters")
        
        # Save
        joblib.dump(kmeans, os.path.join(self.models_dir, 'cluster_model.pkl'))
        joblib.dump(scaler, os.path.join(self.models_dir, 'cluster_scaler.pkl'))
        
        return kmeans
    
    def run_all(self):
        """Train all models"""
        print("Starting ML Training Pipeline")
        print("=" * 50)
        
        if self.load_data() is None:
            return
        
        self.train_threat_prediction()
        self.train_severity_prediction()
        self.train_casualty_prediction()
        self.train_region_clustering()
        
        print("\n" + "=" * 50)
        print("✅ All models trained and saved to 'models/' directory!")
        
        # List saved models
        print("\n📁 Saved Models:")
        for f in os.listdir(self.models_dir):
            print(f"  - {f}")

if __name__ == "__main__":
    trainer = IndiaMLTrainer()
    trainer.run_all()