"""
Step 2: Trip Distribution Model
Distributes trips between origin-destination (O-D) pairs using
HTS origin-destination data and Gravity Model approach.
"""

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
import warnings
warnings.filterwarnings('ignore')


class TripDistribution:
    """
    Trip Distribution Model using HTS O-D data and Gravity Model.
    """
    
    def __init__(self, hts_file: str = 'HTS.xlsx', zones_data: pd.DataFrame = None):
        """
        Initialize Trip Distribution model with HTS data.
        """
        self.hts_data = pd.read_excel(hts_file)
        self.zones_data = zones_data
        self.zone_coords = None
        self.distance_matrix = None
        self.od_matrix = None
        self.friction_factors = None
        self.hts_od_matrix = None
        self.zones_list = None
        self.process_hts_od_data()
        
    def process_hts_od_data(self):
        """
        Extract O-D patterns from HTS data.
        """
        print("Processing HTS O-D data...")
        
        # Get unique zones
        self.zones_list = sorted(self.hts_data['Zones'].unique())
        print(f"Zones: {self.zones_list}")
        
        # Initialize O-D matrix
        n_zones = len(self.zones_list)
        self.hts_od_matrix = pd.DataFrame(0.0, index=self.zones_list, columns=self.zones_list)
        
        # Extract origin-destination patterns from HTS
        dest_cols = ['Destination [Father]', 'Destination [Mother]', 
                    'Destination [Child 1]', 'Destination [Child 2]',
                    'Destination [Child 3]', 'Destination [Child 4]',
                    'Destination [Child 5]', 'Destination [Another Member]']
        
        for idx, row in self.hts_data.iterrows():
            origin = row['Zones']
            num_trips = row['Number Of Trips']
            
            for col in dest_cols:
                if pd.notna(row[col]):
                    destination = row[col]
                    if destination in self.zones_list and origin in self.zones_list:
                        # Count valid destinations for trip distribution
                        valid_dests = [d for d in [row[c] for c in dest_cols] if pd.notna(d)]
                        self.hts_od_matrix.loc[origin, destination] += num_trips / max(len(valid_dests), 1)
        
        print(f"\nHTS O-D Matrix (Observed from survey):")
        print(self.hts_od_matrix.round(2))
        
        # Create zone coordinates
        self.zone_coords = pd.DataFrame({
            'zone_id': self.zones_list,
            'x_coord': np.linspace(0, 100, len(self.zones_list)),
            'y_coord': np.linspace(0, 100, len(self.zones_list))
        })
        
        print(f"\nZone coordinates:")
        print(self.zone_coords)
        
    def calculate_distance_matrix(self) -> np.ndarray:
        """
        Calculate distance matrix between zones.
        """
        coords = self.zone_coords[['x_coord', 'y_coord']].values
        self.distance_matrix = cdist(coords, coords, metric='euclidean')
        print(f"\nDistance Matrix (km):")
        print(pd.DataFrame(self.distance_matrix, index=self.zones_list, columns=self.zones_list).round(2))
        return self.distance_matrix
    
    def calculate_friction_factors(self, power: float = -2.0, 
                                     max_distance: float = 200.0) -> np.ndarray:
        """
        Calculate friction factors based on distance decay function.
        Friction Factor = distance ^ power
        """
        if self.distance_matrix is None:
            self.calculate_distance_matrix()
        
        with np.errstate(divide='ignore', invalid='ignore'):
            self.friction_factors = np.power(self.distance_matrix + 1, power)
        
        self.friction_factors[self.distance_matrix > max_distance] = 0.0001
        np.fill_diagonal(self.friction_factors, 1.0)
        
        print(f"\nFriction Factors (Distance Decay):")
        print(pd.DataFrame(self.friction_factors, index=self.zones_list, columns=self.zones_list).round(4))
        return self.friction_factors
    
    def gravity_model(self, productions: np.ndarray = None, attractions: np.ndarray = None,
                     iterations: int = 10) -> pd.DataFrame:
        """
        Apply Gravity Model with Furness method (doubly constrained).
        T_ij = P_i * A_j * F_ij * B_i * B_j
        """
        if productions is None or attractions is None:
            if self.zones_data is None:
                raise ValueError("Provide productions and attractions or zones_data")
            productions = self.zones_data['trip_production'].values
            attractions = self.zones_data['trip_attraction'].values
        
        if self.friction_factors is None:
            self.calculate_friction_factors()
        
        n_zones = len(productions)
        balance_i = np.ones(n_zones)
        balance_j = np.ones(n_zones)
        
        print(f"\n" + "="*80)
        print("Running Gravity Model (Furness Method)")
        print("="*80)
        print(f"Iterations: {iterations}")
        print(f"Productions: {productions}")
        print(f"Attractions: {attractions}")
        
        # Iteratively balance rows and columns
        for iteration in range(iterations):
            for i in range(n_zones):
                row_sum = 0
                for j in range(n_zones):
                    element = (productions[i] * attractions[j] * 
                             self.friction_factors[i, j] * 
                             balance_i[i] * balance_j[j])
                    row_sum += element
                
                if row_sum > 0:
                    balance_i[i] = productions[i] / row_sum
            
            for j in range(n_zones):
                col_sum = 0
                for i in range(n_zones):
                    element = (productions[i] * attractions[j] * 
                             self.friction_factors[i, j] * 
                             balance_i[i] * balance_j[j])
                    col_sum += element
                
                if col_sum > 0:
                    balance_j[j] = attractions[j] / col_sum
        
        # Calculate final O-D matrix
        self.od_matrix = np.zeros((n_zones, n_zones))
        for i in range(n_zones):
            for j in range(n_zones):
                self.od_matrix[i, j] = (productions[i] * attractions[j] * 
                                       self.friction_factors[i, j] * 
                                       balance_i[i] * balance_j[j])
        
        od_df = pd.DataFrame(
            self.od_matrix,
            index=self.zones_list,
            columns=self.zones_list
        )
        od_df.index.name = 'Origin'
        od_df.columns.name = 'Destination'
        
        print(f"\nModeled O-D Matrix:")
        print(od_df.round(2))
        
        return od_df
    
    def get_od_matrix(self) -> pd.DataFrame:
        """Return O-D matrix as DataFrame."""
        if self.od_matrix is None:
            raise ValueError("Run gravity_model first")
        return pd.DataFrame(self.od_matrix, index=self.zones_list, columns=self.zones_list)


# Main execution
if __name__ == "__main__":
    try:
        from step1_trip_generation import TripGeneration
        
        print("=" * 100)
        print("STEP 2: TRIP DISTRIBUTION MODEL")
        print("=" * 100)
        
        # Get results from Step 1
        tg = TripGeneration('HTS.xlsx')
        tg.calculate_correlation()
        tg.fit_ols_regression()
        tg.calculate_trip_production()
        tg.calculate_trip_attraction()
        results = tg.get_results()
        
        print("\n" + "=" * 100)
        print("Step 1 Results Summary")
        print("=" * 100)
        print(results.to_string(index=False))
        
        # Run Trip Distribution
        td = TripDistribution('HTS.xlsx', results)
        
        # Show HTS O-D patterns
        print("\n" + "=" * 100)
        print("HTS Observed O-D Patterns (from survey)")
        print("=" * 100)
        print(td.hts_od_matrix.round(2))
        
        # Apply Gravity Model
        productions = results['trip_production'].values
        attractions = results['trip_attraction'].values
        od_matrix = td.gravity_model(productions, attractions)
        
        print("\n" + "=" * 100)
        print("Modeled O-D Matrix (Gravity Model Results)")
        print("=" * 100)
        print(od_matrix.round(2))
        
        print(f"\nTotal Trips: {od_matrix.sum().sum():.0f}")
        
        od_matrix.to_csv('step2_trip_distribution_results.csv')
        print("\nResults saved to 'step2_trip_distribution_results.csv'")
        
    except Exception as e:
        print(f"Error: {str(e)}")
        import traceback
        traceback.print_exc()
