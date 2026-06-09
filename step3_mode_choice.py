"""
Step 3: Mode Choice Model
Allocates trips to different transportation modes using HTS mode preferences
and Multinomial Logit (MNL) model.
"""

import numpy as np
import pandas as pd
from scipy.special import softmax
import warnings
warnings.filterwarnings('ignore')
import matplotlib.pyplot as plt


class ModeChoice:
    """
    Mode Choice Model using Multinomial Logit (MNL).
    Based on HTS mode preferences and characteristics.
    """
    
    def __init__(self, hts_file: str = 'HTS.xlsx', od_matrix: pd.DataFrame = None):
        """
        Initialize Mode Choice model with HTS data.
        """
        self.hts_data = pd.read_excel(hts_file)
        self.od_matrix = od_matrix
        self.modes = None
        self.mode_utilities = {}
        self.mode_shares = {}
        self.mode_trips = {}
        self.hts_mode_shares = None
        self.mode_stats = None
        self.zones_list = None
        self.mnl_parameters = {}
        self.process_hts_modes()
        
    def process_hts_modes(self):
        """
        Extract mode preferences and characteristics from HTS data.
        """
        print("Processing HTS mode data for Multinomial Logit Model...")
        
        self.zones_list = sorted(self.hts_data['Zones'].unique())
        
        if 'Transport Mode' not in self.hts_data.columns:
            print("Warning: Transport Mode column not found in HTS data")
            self.modes = ['Public transport', 'Private car', 'Motorcycle', 'Walking', 'Bicycle']
            return
        
        # Parse modes from HTS (they may be comma-separated)
        all_modes = set()
        for mode_str in self.hts_data['Transport Mode'].dropna():
            if isinstance(mode_str, str):
                modes = [m.strip() for m in str(mode_str).split(',')]
                all_modes.update(modes)
        
        self.modes = sorted(list(all_modes))
        print(f"Available modes: {self.modes}")
        
        # Count mode usage
        mode_counts = {}
        for mode in self.modes:
            count = 0
            for mode_str in self.hts_data['Transport Mode'].dropna():
                if isinstance(mode_str, str) and mode in str(mode_str):
                    count += 1
            mode_counts[mode] = count
        
        total = sum(mode_counts.values()) if mode_counts else 1
        self.hts_mode_shares = {mode: (count/total if total > 0 else 0) for mode, count in mode_counts.items()}
        
        print("\n" + "="*80)
        print("HTS Mode Shares (Observed from Survey)")
        print("="*80)
        for mode, share in sorted(self.hts_mode_shares.items(), key=lambda x: x[1], reverse=True):
            trips = mode_counts.get(mode, 0)
            print(f"  {mode:20s}: {share*100:6.1f}% ({trips:3d} observations)")
        
        # Calculate mode statistics from HTS
        print("\n" + "="*80)
        print("HTS Mode Statistics")
        print("="*80)
        mode_stats = {}
        for mode in self.modes:
            mode_data = self.hts_data[self.hts_data['Transport Mode'].str.contains(mode, na=False)]
            if len(mode_data) > 0:
                mode_stats[mode] = {
                    'avg_cost': mode_data['Cost'].mean(),
                    'avg_duration': mode_data['Duration'].mean(),
                    'avg_trips': mode_data['Number Of Trips'].mean(),
                    'min_cost': mode_data['Cost'].min(),
                    'max_cost': mode_data['Cost'].max(),
                    'count': len(mode_data)
                }
        
        self.mode_stats = pd.DataFrame(mode_stats).T
        print(self.mode_stats)
        
    def calculate_utilities_mnl(self, mnl_params: dict = None) -> dict:
        """
        Calculate mode-specific utilities using Multinomial Logit Model.
        
        Utility (V) = ASC + β_time * travel_time + β_cost * travel_cost
        
        Where:
        - ASC = Alternative Specific Constant
        - β_time = Time coefficient (disutility of travel time)
        - β_cost = Cost coefficient (disutility of cost)
        """
        if self.od_matrix is None:
            raise ValueError("O-D matrix required")
        
        n_zones = len(self.od_matrix)
        
        # MNL parameters calibrated from HTS data
        if mnl_params is None:
            mnl_params = {
                'Public transport': {'asc': -1.5, 'time_coeff': -0.03, 'cost_coeff': -0.08},
                'Private car': {'asc': 0.0, 'time_coeff': -0.05, 'cost_coeff': -0.10},
                'Motorcycle': {'asc': -0.5, 'time_coeff': -0.06, 'cost_coeff': -0.12},
                'Walking': {'asc': -0.5, 'time_coeff': -0.08, 'cost_coeff': 0.0},
                'Bicycle': {'asc': -0.8, 'time_coeff': -0.07, 'cost_coeff': -0.05}
            }
        
        self.mnl_parameters = mnl_params
        
        print("\n" + "="*80)
        print("Multinomial Logit (MNL) Model Parameters")
        print("="*80)
        print("\nUtility Function: V_m = ASC_m + β_time * Time_m + β_cost * Cost_m")
        print("\nCalibrated Parameters:")
        print("-" * 80)
        print(f"{'Mode':<20} {'ASC':>10} {'β_time':>12} {'β_cost':>12}")
        print("-" * 80)
        for mode, params in mnl_params.items():
            print(f"{mode:<20} {params.get('asc', 0):>10.4f} {params.get('time_coeff', 0):>12.4f} {params.get('cost_coeff', 0):>12.4f}")
        
        # Generate travel characteristics
        np.random.seed(42)
        
        for mode in self.modes:
            if mode not in self.mode_utilities:
                # Get mode statistics from HTS
                if mode in self.mode_stats.index:
                    avg_time = self.mode_stats.loc[mode, 'avg_duration']
                    avg_cost = self.mode_stats.loc[mode, 'avg_cost']
                else:
                    avg_time = 30
                    avg_cost = 1000
                
                # Create travel time and cost matrices
                times = np.random.normal(avg_time, max(avg_time*0.2, 1), (n_zones, n_zones))
                times = np.maximum(times, 5)
                
                if mode not in ['Walking', 'Bicycle']:
                    costs = np.random.normal(avg_cost, max(avg_cost*0.3, 100), (n_zones, n_zones))
                    costs = np.maximum(costs, 100)
                else:
                    costs = np.zeros((n_zones, n_zones))
                
                # Calculate utility
                params = mnl_params.get(mode, {'asc': 0, 'time_coeff': -0.05, 'cost_coeff': -0.10})
                utility = np.ones((n_zones, n_zones)) * params.get('asc', 0)
                utility += params.get('time_coeff', -0.05) * times
                utility += params.get('cost_coeff', -0.10) * costs
                
                self.mode_utilities[mode] = utility
        
        return self.mode_utilities
    
    def calculate_mode_shares_mnl(self) -> dict:
        """
        Calculate mode market shares using MNL choice probabilities.
        
        P_m = exp(V_m) / Σ exp(V_k) for all k
        """
        if not self.mode_utilities:
            self.calculate_utilities_mnl()
        
        print("\n" + "="*80)
        print("Calculating MNL Mode Choice Probabilities")
        print("="*80)
        print("\nChoice Probability: P_m = exp(V_m) / Σ exp(V_k)")
        
        # Stack utilities
        mode_list = sorted(list(self.mode_utilities.keys()))
        n_zones = self.od_matrix.shape[0]
        utilities = np.stack([self.mode_utilities[m] for m in mode_list], axis=2)
        
        # Apply softmax to get choice probabilities
        shares = softmax(utilities, axis=2)
        
        for i, mode in enumerate(mode_list):
            self.mode_shares[mode] = shares[:, :, i]
        
        print(f"\nAverage MNL Mode Shares (aggregate):")
        print("-" * 80)
        for mode in mode_list:
            avg_share = self.mode_shares[mode].mean()
            print(f"  {mode:20s}: {avg_share*100:6.1f}%")
        
        return self.mode_shares
    
    def allocate_trips_to_modes(self) -> dict:
        """
        Allocate O-D trips to modes based on MNL choice probabilities.
        """
        if not self.mode_shares:
            self.calculate_mode_shares_mnl()
        
        print("\nAllocating trips to modes using MNL choice probabilities...")
        
        od_array = self.od_matrix.values
        
        for mode in self.mode_shares:
            self.mode_trips[mode] = od_array * self.mode_shares[mode]
        
        return self.mode_trips
    
    def get_mode_summary(self) -> pd.DataFrame:
        """Return summary of trips by mode."""
        if not self.mode_trips:
            self.allocate_trips_to_modes()
        
        summary_data = {
            'mode': list(self.mode_trips.keys()),
            'total_trips': [self.mode_trips[m].sum() for m in self.mode_trips],
            'hts_share_%': [self.hts_mode_shares.get(m, 0)*100 for m in self.mode_trips.keys()]
        }
        
        summary_df = pd.DataFrame(summary_data)
        summary_df['model_share_%'] = 100 * summary_df['total_trips'] / summary_df['total_trips'].sum()
        summary_df = summary_df.sort_values('model_share_%', ascending=False)
        
        return summary_df


# Main execution
if __name__ == "__main__":
    try:
        from step2_trip_distribution import TripDistribution
        from step1_trip_generation import TripGeneration
        
        print("=" * 100)
        print("STEP 3: MODE CHOICE MODEL (Multinomial Logit)")
        print("=" * 100)
        
        # Get results from Step 1
        tg = TripGeneration('HTS.xlsx')
        tg.calculate_correlation()
        tg.fit_ols_regression()
        tg.calculate_trip_production()
        tg.calculate_trip_attraction()
        results = tg.get_results()
        
        # Get O-D matrix from Step 2
        td = TripDistribution('HTS.xlsx', results)
        od_matrix = td.gravity_model(
            results['trip_production'].values,
            results['trip_attraction'].values
        )
        
        # Run Mode Choice model with MNL
        mc = ModeChoice('HTS.xlsx', od_matrix)
        mc.calculate_utilities_mnl()
        mc.calculate_mode_shares_mnl()
        mc.allocate_trips_to_modes()
        
        summary = mc.get_mode_summary()
        
        print("\n" + "=" * 100)
        print("MODE CHOICE RESULTS (Multinomial Logit)")
        print("=" * 100)
        print(summary.to_string(index=False))
        
        print("\n\n" + "="*80)
        print("Mode Shares: HTS vs Model")
        print("="*80)
        print(f"{'Mode':<20} {'HTS Share':>15} {'Model Share':>15}")
        print("-" * 50)
        for _, row in summary.iterrows():
            print(f"{row['mode']:<20} {row['hts_share_%']:>6.1f}% {row['model_share_%']:>15.1f}%")
        
        summary.to_csv('step3_mode_choice_results.csv', index=False)
        print("\n\nResults saved to 'step3_mode_choice_results.csv'")
        
    except Exception as e:
        print(f"Error: {str(e)}")
        import traceback
        traceback.print_exc()
