# data_processor.py
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import get_data_dir


class IndiaDataProcessor:
    def __init__(self):
        self.df = None
        self.data_dir = get_data_dir()
        
    def load_raw_data(self):
        """Load raw data from available raw datasets."""
        print("📂 Loading raw data...")
        
        files = [
            'satp_india_data.csv',
            'india_conflict_data.csv',
            'gtd_india_data.csv'
        ]
        
        all_data = []
        for file in files:
            filepath = os.path.join(self.data_dir, file)
            if os.path.exists(filepath):
                df = pd.read_csv(filepath)
                print(f"✅ Loaded {len(df)} records from {file}")
                all_data.append(df)
        
        if not all_data:
            print("❌ No data files found. Run data_downloader.py first.")
            return None
        
        self.df = pd.concat(all_data, ignore_index=True)
        print(f"✅ Combined {len(self.df)} records from {len(all_data)} raw file(s)")
        return self.df
    
    def clean_data(self):
        """Clean and standardize data"""
        print("🧹 Cleaning data...")
        
        df = self.df.copy()
        
        # Standardize column names without creating duplicate columns
        if 'year' in df.columns and 'iyear' not in df.columns:
            df.rename(columns={'year': 'iyear'}, inplace=True)
        if 'month' in df.columns and 'imonth' not in df.columns:
            df.rename(columns={'month': 'imonth'}, inplace=True)
        if 'day' in df.columns and 'iday' not in df.columns:
            df.rename(columns={'day': 'iday'}, inplace=True)
        if 'region' not in df.columns:
            if 'state' in df.columns:
                df.rename(columns={'state': 'region'}, inplace=True)
            elif 'provstate' in df.columns:
                df.rename(columns={'provstate': 'region'}, inplace=True)
        if 'country' not in df.columns and 'country_txt' in df.columns:
            df.rename(columns={'country_txt': 'country'}, inplace=True)
        if 'group' not in df.columns and 'gname' in df.columns:
            df.rename(columns={'gname': 'group'}, inplace=True)

        # Drop duplicate columns if any were created
        df = df.loc[:, ~df.columns.duplicated()]
        
        # Ensure required columns exist
        required_cols = ['iyear', 'region', 'nkill']
        for col in required_cols:
            if col not in df.columns:
                df[col] = np.nan
        
        # Fill missing values
        df['nkill'] = df['nkill'].fillna(0)
        df['nwound'] = df['nwound'].fillna(0)
        df['iyear'] = df['iyear'].fillna(2020).astype(int)
        
        # Create date columns
        if 'imonth' not in df.columns:
            df['imonth'] = 1
        if 'iday' not in df.columns:
            df['iday'] = 1
        
        df['imonth'] = df['imonth'].fillna(1).astype(int)
        df['iday'] = df['iday'].fillna(1).astype(int)
        
        # Create date
        df['date'] = pd.to_datetime(
            {
                'year': df['iyear'].astype(int),
                'month': df['imonth'].astype(int),
                'day': df['iday'].astype(int),
            },
            errors='coerce'
        )
        
        self.df = df
        print(f"✅ Cleaned data: {len(df)} records")
        return df
    
    def create_military_features(self):
        """Create India-specific military features"""
        print("🎯 Creating military features...")
        
        df = self.df.copy()
        
        # 1. THREAT SCORE (0-100)
        df['threat_score'] = 0
        df['threat_score'] += df['nkill'] * 4
        df['threat_score'] += df['nwound'] * 0.5
        
        # Regional weighting
        region_weights = {
            'Jammu & Kashmir': 1.5,
            'Punjab': 1.3,
            'Assam': 1.2,
            'Manipur': 1.2,
            'Nagaland': 1.1,
            'Chhattisgarh': 1.2,
            'Jharkhand': 1.1
        }
        df['region_weight'] = df['region'].apply(lambda region: region_weights.get(region, 1.0))
        
        df['threat_score'] *= df['region_weight']
        df['threat_score'] = df['threat_score'].clip(0, 100)
        
        # 2. THREAT LEVEL (1-5)
        df['threat_level'] = pd.cut(
            df['threat_score'],
            bins=[-1, 10, 25, 50, 75, 100],
            labels=[1, 2, 3, 4, 5]
        ).astype(int)
        
        # 3. CONFLICT TYPE
        df['conflict_type'] = 'Other'
        df.loc[df['region'] == 'Jammu & Kashmir', 'conflict_type'] = 'Cross-Border Terrorism'
        df.loc[df['region'].isin(['Chhattisgarh', 'Jharkhand', 'Odisha']), 'conflict_type'] = 'Left-Wing Extremism'
        df.loc[df['region'].isin(['Assam', 'Manipur', 'Nagaland']), 'conflict_type'] = 'Northeast Insurgency'
        df.loc[df['region'] == 'Punjab', 'conflict_type'] = 'Khalistan Militancy'
        
        # 4. SEVERITY CATEGORY
        df['severity'] = 'Low'
        df.loc[df['nkill'] >= 10, 'severity'] = 'High'
        df.loc[(df['nkill'] >= 3) & (df['nkill'] < 10), 'severity'] = 'Medium'
        
        # 5. ATTACK CATEGORY
        if 'attacktype' in df.columns:
            attack_mapping = {
                'Explosion': 'Explosive',
                'Armed Assault': 'Kinetic',
                'Assassination': 'Targeted',
                'Hostage Taking': 'Hostage',
                'Infrastructure Attack': 'Infrastructure'
            }
            df['attack_category'] = df['attacktype'].apply(
                lambda value: attack_mapping.get(value, 'Other')
            )
        else:
            df['attack_category'] = 'Unknown'
        
        # 6. TARGET CATEGORY
        if 'target' in df.columns:
            target_mapping = {
                'Military': 'Military',
                'Security Forces': 'Military',
                'Police': 'Security Forces',
                'Civilians': 'Civilian',
                'Government': 'Government',
                'Infrastructure': 'Infrastructure'
            }
            df['target_category'] = df['target'].apply(
                lambda value: target_mapping.get(value, 'Other')
            )
        else:
            df['target_category'] = 'Unknown'
        
        # 7. MILITARY RELEVANCE (0-100)
        df['military_relevance'] = 0
        df.loc[df['target_category'] == 'Military', 'military_relevance'] = 50
        df.loc[df['target_category'] == 'Security Forces', 'military_relevance'] = 30
        df.loc[df['attack_category'] == 'Armed Assault', 'military_relevance'] += 20
        df.loc[df['nkill'] >= 5, 'military_relevance'] += 10
        df['military_relevance'] = df['military_relevance'].clip(0, 100)
        
        # 8. GROUP ACTIVITY SCORE
        if 'group' in df.columns:
            group_counts = df['group'].value_counts()
            df['group_activity'] = df['group'].apply(lambda value: group_counts.get(value, 0))
            df['group_activity_normalized'] = df['group_activity'] / group_counts.max() * 100
        else:
            df['group_activity_normalized'] = 50
        
        # 9. REGION THREAT INDEX
        region_threat = df.groupby('region')['threat_score'].mean()
        df['region_threat_index'] = df['region'].apply(lambda value: region_threat.get(value, 0))
        
        # 10. YEAR-OVER-YEAR CHANGE
        yearly_avg = df.groupby('iyear')['threat_score'].mean()
        df['yearly_trend'] = df['iyear'].map(yearly_avg)
        year_over_year = yearly_avg.pct_change().fillna(0)
        df['trend_change'] = df['iyear'].map(year_over_year).fillna(0)
        
        self.df = df
        print("✅ Military features created!")
        return df
    
    def save_processed_data(self):
        """Save processed data"""
        output_file = os.path.join(self.data_dir, 'india_processed.csv')
        self.df.to_csv(output_file, index=False)
        print(f"✅ Saved {len(self.df)} records to {output_file}")
        return self.df
    
    def run_pipeline(self):
        """Run full processing pipeline"""
        print("🚀 Starting India Data Processing")
        print("=" * 50)
        
        if self.load_raw_data() is None:
            return None
        
        self.clean_data()
        self.create_military_features()
        self.save_processed_data()
        
        print("=" * 50)
        print("✅ Processing complete!")
        
        # Print summary
        print(f"\n📊 Dataset Summary:")
        print(f"  - Records: {len(self.df):,}")
        print(f"  - Years: {self.df['iyear'].min()} - {self.df['iyear'].max()}")
        print(f"  - Regions: {self.df['region'].nunique()}")
        print(f"  - Threat Level Distribution:")
        print(self.df['threat_level'].value_counts().sort_index())
        
        return self.df

if __name__ == "__main__":
    processor = IndiaDataProcessor()
    processor.run_pipeline()