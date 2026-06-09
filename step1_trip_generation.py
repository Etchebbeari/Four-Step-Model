"""
Step 1: Trip Generation Model
Calculates the number of trips produced and attracted by each zone
based on HTS (Household Travel Survey) data using OLS Regression.
Number of Trips is used as the dependent variable.
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple
import warnings
warnings.filterwarnings('ignore')
from scipy import stats
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler


class TripGeneration:
    """
    Trip Generation Model using OLS Regression with HTS data.
    Uses Number of Trips as dependent variable.
    """
    
    def __init__(self, hts_file: str = 'HTS.xlsx'):
        """
        Initialize Trip Generation model with HTS data.
        
        Args:
            hts_file: Path to HTS.xlsx file
        """
        self.hts_data = pd.read_excel(hts_file)
        self.zones_data = None
        self.trip_productions = None
        self.trip_attractions = None
        self.regression_model = None
        self.regression_stats = {}
        self.correlation_matrix = None
        self.process_hts_data()
        
    def process_hts_data(self):
        """
        Process HTS data to extract zone-level characteristics.
        """
        print("Processing HTS data...")
        print(f"Total households in survey: {len(self.hts_data)}")
        print(f"\nColumns available: {list(self.hts_data.columns)}")
        
        # Extract zones
        zones = self.hts_data['Zones'].unique()
        print(f"\nZones identified: {zones}")
        
        zones_list = []
        
        for zone in zones:
            zone_data = self.hts_data[self.hts_data['Zones'] == zone]
            
            # Age columns for counting household members
            age_cols = ['Age [Father]', 'Age [Mother]', 'Age [Child 1]', 
                       'Age [Child 2]', 'Age [Child 3]', 'Age [Child 4]', 
                       'Age [Child 5]', 'Age [Another Member]']
            
            household_members = zone_data[age_cols].notna().sum(axis=1).mean()
            
            # Count employment
            employment_cols = ['Occupations [Father]', 'Occupations [Mother]', 
                             'Occupations [Child 1]', 'Occupations [Child 2]',
                             'Occupations [Child 3]', 'Occupations [Child 4]',
                             'Occupations [Child 5]', 'Occupations [Another Member]']
            
            employed_count = 0
            for col in employment_cols:
                if col in self.hts_data.columns:
                    employed = zone_data[col].notna() & (zone_data[col] != 'Student')
                    employed_count += employed.sum()
            
            # Income mapping
            income_mapping = {
                'Less than 50k': 35000,
                '50k-75k': 62500,
                '75k-100k': 87500,
                '100k-500k': 300000,
                'Above 500k': 750000
            }
            avg_income = zone_data['Income'].map(income_mapping).mean()
            
            # Car ownership
            car_ownership = zone_data['Car Ownership'].mean()
            
            # Population density
            density_mapping = {'Low': 1, 'Medium': 2, 'High': 3}
            population_density = zone_data['Population Density'].map(density_mapping).mean()
            
            # Trip characteristics (dependent variable)
            total_trips = zone_data['Number Of Trips'].sum()
            avg_trips_per_household = zone_data['Number Of Trips'].mean()
            
            # Employment status
            employed_ratio = (zone_data['Employment Status'] == 'Employed').sum() / len(zone_data)
            
            zones_list.append({
                'zone_id': zone,
                'population': len(zone_data),
                'households': len(zone_data),
                'avg_household_size': zone_data['Household Size'].mean(),
                'household_members': household_members,
                'employment': employed_count,
                'employed_ratio': employed_ratio,
                'avg_income': avg_income,
                'car_ownership': car_ownership,
                'population_density': population_density,
                'total_trips': total_trips,
                'avg_trips_per_household': avg_trips_per_household,
                'avg_trip_duration': zone_data['Duration'].mean(),
                'avg_trip_cost': zone_data['Cost'].mean()
            })
        
        self.zones_data = pd.DataFrame(zones_list)
        
        # Estimate retail area
        self.zones_data['retail_area'] = (self.zones_data['population_density'] * 
                                          self.zones_data['population'] * 500).astype(int)
        
        print(f"\nProcessed {len(self.zones_data)} zones")
        print("\nZone Summary Data:")
        print(self.zones_data.to_string())
        
    def calculate_correlation(self) -> pd.DataFrame:
        """
        Calculate correlation matrix between independent and dependent variables.
        """
        print("\n" + "="*80)
        print("CORRELATION ANALYSIS")
        print("="*80)
        
        # Select numeric columns for correlation
        numeric_cols = [
            'population', 'households', 'avg_household_size', 'household_members',
            'employment', 'employed_ratio', 'avg_income', 'car_ownership',
            'population_density', 'total_trips', 'avg_trips_per_household'
        ]
        
        correlation_data = self.zones_data[numeric_cols].corr()
        self.correlation_matrix = correlation_data
        
        # Extract correlations with dependent variable (total_trips)
        print("\nCorrelation with Total Trips (Dependent Variable):")
        print("-" * 50)
        trip_correlations = correlation_data['total_trips'].sort_values(ascending=False)
        for var, corr in trip_correlations.items():
            print(f"{var:30s}: {corr:7.4f}")
        
        return correlation_data
    
    def fit_ols_regression(self) -> Dict:
        """
        Fit OLS regression model with Number of Trips as dependent variable.
        """
        print("\n" + "="*80)
        print("OLS REGRESSION - TRIP PRODUCTION MODEL")
        print("="*80)
        
        # Prepare data
        independent_vars = [
            'population', 'households', 'avg_household_size',
            'employment', 'employed_ratio', 'avg_income', 
            'car_ownership', 'population_density'
        ]
        
        X = self.zones_data[independent_vars].values
        y = self.zones_data['total_trips'].values  # Dependent variable
        
        # Standardize features for better interpretation
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Fit OLS regression
        self.regression_model = LinearRegression()
        self.regression_model.fit(X_scaled, y)
        
        # Calculate R-squared and adjusted R-squared
        y_pred = self.regression_model.predict(X_scaled)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r_squared = 1 - (ss_res / ss_tot)
        
        n = len(y)
        k = len(independent_vars)
        adjusted_r_squared = 1 - ((1 - r_squared) * (n - 1) / (n - k - 1))
        
        # RMSE
        rmse = np.sqrt(np.mean((y - y_pred) ** 2))
        
        # Store statistics
        self.regression_stats = {
            'R_squared': r_squared,
            'Adjusted_R_squared': adjusted_r_squared,
            'RMSE': rmse,
            'Intercept': self.regression_model.intercept_,
            'Coefficients': dict(zip(independent_vars, self.regression_model.coef_))
        }
        
        print(f"\nRegression Results:")
        print(f"  R-squared: {r_squared:.4f}")
        print(f"  Adjusted R-squared: {adjusted_r_squared:.4f}")
        print(f"  RMSE: {rmse:.2f}")
        print(f"  Intercept: {self.regression_model.intercept_:.4f}")
        
        print(f"\nRegression Coefficients (Standardized):")
        print("-" * 50)
        for var, coef in zip(independent_vars, self.regression_model.coef_):
            print(f"{var:30s}: {coef:10.4f}")
        
        return self.regression_stats
    
    def calculate_trip_production(self) -> pd.Series:
        """
        Calculate trip productions using regression model.
        """
        print("\n" + "="*80)
        print("CALCULATING TRIP PRODUCTIONS")
        print("="*80)
        
        # Use observed trips from HTS as productions
        self.zones_data['trip_production'] = self.zones_data['total_trips']
        self.trip_productions = self.zones_data['trip_production']
        
        print("\nTrip Productions by Zone:")
        for idx, row in self.zones_data.iterrows():
            print(f"  {row['zone_id']}: {row['trip_production']:.0f} trips")
        
        return self.trip_productions
    
    def calculate_trip_attraction(self) -> pd.Series:
        """
        Calculate trip attractions based on employment and commercial activity.
        """
        print("\n" + "="*80)
        print("CALCULATING TRIP ATTRACTIONS")
        print("="*80)
        
        # Trip attraction model
        self.zones_data['trip_attraction'] = (
            1.5 * self.zones_data['employment'] +
            0.00008 * self.zones_data['retail_area'] +
            0.2 * self.zones_data['population']
        )
        
        self.trip_attractions = self.zones_data['trip_attraction']
        
        print("\nTrip Attractions by Zone:")
        for idx, row in self.zones_data.iterrows():
            print(f"  {row['zone_id']}: {row['trip_attraction']:.0f} trips")
        
        return self.trip_attractions
    
    def balance_trips(self) -> Tuple[pd.Series, pd.Series]:
        """
        Balance trip productions and attractions.
        """
        if self.trip_productions is None or self.trip_attractions is None:
            raise ValueError("Calculate productions and attractions first")
        
        total_production = self.trip_productions.sum()
        total_attraction = self.trip_attractions.sum()
        
        print(f"\nTotal Production: {total_production:.0f}")
        print(f"Total Attraction (before balancing): {total_attraction:.0f}")
        
        if total_attraction > 0:
            scale_factor = total_production / total_attraction
            balanced_attractions = self.trip_attractions * scale_factor
        else:
            balanced_attractions = self.trip_attractions
        
        print(f"Scale Factor: {scale_factor:.3f}")
        print(f"Total Attraction (after balancing): {balanced_attractions.sum():.0f}")
        
        self.zones_data['trip_attraction_balanced'] = balanced_attractions
        return self.trip_productions, balanced_attractions
    
    def get_results(self) -> pd.DataFrame:
        """Return trip generation results."""
        results = self.zones_data[[
            'zone_id', 'population', 'households', 'employment',
            'avg_income', 'population_density', 'car_ownership',
            'avg_trip_duration', 'avg_trip_cost'
        ]].copy()
        results['trip_production'] = self.trip_productions
        results['trip_attraction'] = self.trip_attractions
        return results
    
    def analyze_hts_patterns(self) -> Dict:
        """
        Analyze HTS data patterns.
        """
        analysis = {}
        
        if 'Gender' in self.hts_data.columns:
            gender_trips = self.hts_data.groupby('Gender')['Number Of Trips'].agg(['sum', 'mean', 'count'])
            analysis['trips_by_gender'] = gender_trips
        
        if 'Status' in self.hts_data.columns:
            status_trips = self.hts_data.groupby('Status')['Number Of Trips'].agg(['sum', 'mean', 'count'])
            analysis['trips_by_marital_status'] = status_trips
        
        if 'Employment Status' in self.hts_data.columns:
            employment_trips = self.hts_data.groupby('Employment Status')['Number Of Trips'].agg(['sum', 'mean', 'count'])
            analysis['trips_by_employment'] = employment_trips
        
        if 'Transport Mode' in self.hts_data.columns:
            mode_trips = self.hts_data.groupby('Transport Mode')['Number Of Trips'].agg(['sum', 'mean', 'count'])
            analysis['trips_by_mode'] = mode_trips
        
        if 'Transport Mode' in self.hts_data.columns:
            mode_stats = self.hts_data.groupby('Transport Mode').agg({
                'Cost': ['mean', 'min', 'max'],
                'Duration': ['mean', 'min', 'max'],
                'Number Of Trips': 'mean'
            })
            analysis['mode_statistics'] = mode_stats
        
        analysis['household_size_vs_trips'] = self.hts_data.groupby('Household Size')['Number Of Trips'].agg(['sum', 'mean', 'count'])
        
        if 'Income' in self.hts_data.columns:
            analysis['income_vs_trips'] = self.hts_data.groupby('Income')['Number Of Trips'].agg(['sum', 'mean', 'count'])
        
        if 'Car Ownership' in self.hts_data.columns:
            analysis['car_ownership_vs_trips'] = self.hts_data.groupby('Car Ownership')['Number Of Trips'].agg(['sum', 'mean', 'count'])
        
        return analysis


# Main execution
if __name__ == "__main__":
    try:
        # Initialize Trip Generation model
        tg = TripGeneration('HTS.xlsx')
        
        # Calculate correlations
        tg.calculate_correlation()
        
        # Fit OLS regression
        tg.fit_ols_regression()
        
        # Calculate trip productions and attractions
        tg.calculate_trip_production()
        tg.calculate_trip_attraction()
        prod, attr = tg.balance_trips()
        
        # Get results
        results = tg.get_results()
        
        print("\n" + "=" * 100)
        print("STEP 1: TRIP GENERATION RESULTS")
        print("=" * 100)
        print(results.to_string(index=False))
        
        # Analyze HTS patterns
        print("\n" + "=" * 100)
        print("HTS DATA ANALYSIS")
        print("=" * 100)
        
        analysis = tg.analyze_hts_patterns()
        
        for key, value in analysis.items():
            print(f"\n{key.upper().replace('_', ' ')}:")
            print(value)
        
        # Save results
        results.to_csv('step1_trip_generation_results.csv', index=False)
        print("\n\nResults saved to 'step1_trip_generation_results.csv'")
        
    except FileNotFoundError:
        print("Error: HTS.xlsx file not found.")
    except Exception as e:
        print(f"Error: {str(e)}")
        import traceback
        traceback.print_exc()
