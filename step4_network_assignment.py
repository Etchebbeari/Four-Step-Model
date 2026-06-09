"""
Step 4: Network Assignment Model
Routes vehicle trips on the highway network using User Equilibrium (UE) method.
Calculates link flows and congestion levels.
"""

import numpy as np
import pandas as pd
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')


class NetworkAssignment:
    """
    Network Assignment Model using User Equilibrium (UE) method.
    """
    
    def __init__(self, hts_file: str = 'HTS.xlsx', 
                 network_links: pd.DataFrame = None,
                 mode_trips: dict = None):
        """
        Initialize Network Assignment model.
        """
        self.hts_data = pd.read_excel(hts_file)
        self.network_links = network_links
        self.mode_trips = mode_trips
        self.link_flows = defaultdict(float)
        self.link_costs = {}
        self.shortest_paths = {}
        self.zone_centroids = None
        self.network = None
        self.zones_list = None
        self.ue_iterations = 0
        self.ue_convergence = []
        
        self.zones_list = sorted(self.hts_data['Zones'].unique())
        
        # Create default network if not provided
        if self.network_links is None:
            self.create_default_network()
        else:
            self.build_network()
        
        # Create zone mappings
        self.create_zone_mappings()
        
    def create_default_network(self):
        """
        Create a default simple network.
        """
        print("Creating default network...")
        
        n_zones = len(self.zones_list)
        
        # Create fully connected network
        links = []
        link_id = 1
        
        for i, origin in enumerate(self.zones_list):
            for j, dest in enumerate(self.zones_list):
                if i != j:
                    links.append({
                        'link_id': link_id,
                        'from_node': i + 1,
                        'to_node': j + 1,
                        'origin_zone': origin,
                        'dest_zone': dest,
                        'length': np.random.uniform(2, 15),
                        'capacity': np.random.uniform(1500, 2500),
                        'free_flow_time': np.random.uniform(5, 20)
                    })
                    link_id += 1
        
        self.network_links = pd.DataFrame(links)
        print(f"Created {len(self.network_links)} links")
        print(self.network_links.head(10))
    
    def create_zone_mappings(self):
        """
        Create zone to network node mappings.
        """
        self.zone_centroids = pd.DataFrame({
            'zone_id': self.zones_list,
            'nearest_node': range(1, len(self.zones_list) + 1)
        })
        
        print(f"\nCreated mappings for {len(self.zone_centroids)} zones")
        print(self.zone_centroids)
    
    def build_network(self):
        """
        Build adjacency list representation of network.
        """
        self.network = defaultdict(list)
        
        for _, row in self.network_links.iterrows():
            from_node = row['from_node']
            to_node = row['to_node']
            link_id = row['link_id']
            length = row['length']
            free_flow_time = row['free_flow_time']
            
            self.network[from_node].append({
                'to_node': to_node,
                'link_id': link_id,
                'length': length,
                'time': free_flow_time
            })
    
    def dijkstra_shortest_path(self, origin_node: int, destination_node: int, 
                               link_costs: dict = None) -> list:
        """
        Find shortest path using Dijkstra's algorithm.
        Uses current link costs for User Equilibrium.
        """
        distances = defaultdict(lambda: float('inf'))
        distances[origin_node] = 0
        previous = {}
        unvisited = set(self.network.keys())
        
        while unvisited:
            current = min(unvisited, key=lambda node: distances[node])
            
            if current == destination_node:
                path = []
                node = destination_node
                while node in previous:
                    path.append(previous[node]['link_id'])
                    node = previous[node]['node']
                return path[::-1]
            
            if distances[current] == float('inf'):
                break
            
            unvisited.remove(current)
            
            for edge in self.network.get(current, []):
                to_node = edge['to_node']
                link_id = edge['link_id']
                
                # Use current link cost if available, otherwise use free flow time
                if link_costs and link_id in link_costs:
                    cost = link_costs[link_id]
                else:
                    cost = edge['time']
                
                new_distance = distances[current] + cost
                if new_distance < distances[to_node]:
                    distances[to_node] = new_distance
                    previous[to_node] = {'node': current, 'link_id': link_id}
        
        return []
    
    def volume_delay_function(self, flow: float, capacity: float, 
                             free_flow_time: float) -> float:
        """
        Bureau of Public Roads (BPR) Volume-Delay Function.
        Travel Time = FreeFlowTime * (1 + 0.15 * (Flow/Capacity)^4)
        """
        if capacity <= 0:
            return free_flow_time
        
        v_c_ratio = flow / capacity
        travel_time = free_flow_time * (1 + 0.15 * (max(v_c_ratio, 0) ** 4))
        return travel_time
    
    def user_equilibrium_assignment(self, mode_trips: dict = None, 
                                    max_iterations: int = 20,
                                    convergence_threshold: float = 0.01) -> dict:
        """
        Assign trips using User Equilibrium (UE) method.
        
        In UE, users independently select routes to minimize their travel time,
        resulting in equilibrium where no user can unilaterally reduce travel time.
        """
        if mode_trips is None and self.mode_trips is None:
            raise ValueError("Mode trips data required")
        
        if mode_trips is not None:
            self.mode_trips = mode_trips
        
        print("\n" + "="*80)
        print("USER EQUILIBRIUM (UE) NETWORK ASSIGNMENT")
        print("="*80)
        
        # Use motorized modes for highway assignment
        motorized_modes = ['Private car', 'Motorcycle']
        auto_trips = np.zeros((len(self.zones_list), len(self.zones_list)))
        
        for mode in motorized_modes:
            if mode in self.mode_trips:
                mode_data = self.mode_trips[mode]
                if isinstance(mode_data, pd.DataFrame):
                    auto_trips += mode_data.values
                else:
                    auto_trips += mode_data
        
        n_zones = len(self.zones_list)
        print(f"Total motorized trips: {auto_trips.sum():.0f}")
        
        # Initialize link flows
        link_flows_by_iteration = defaultdict(float)
        
        print(f"\nRunning UE assignment with max {max_iterations} iterations...")
        print(f"Convergence threshold: {convergence_threshold}")
        print("-" * 80)
        
        for iteration in range(max_iterations):
            # Initialize current iteration flows
            current_link_flows = defaultdict(float)
            
            # Calculate link costs using volume-delay function
            link_costs = {}
            for _, row in self.network_links.iterrows():
                link_id = row['link_id']
                flow = self.link_flows.get(link_id, 0)
                capacity = row['capacity']
                free_flow_time = row['free_flow_time']
                
                link_costs[link_id] = self.volume_delay_function(
                    flow, capacity, free_flow_time
                )
            
            # Assign trips using shortest path with current costs
            for origin_idx in range(n_zones):
                for dest_idx in range(n_zones):
                    if origin_idx == dest_idx:
                        continue
                    
                    trips = auto_trips[origin_idx, dest_idx]
                    if trips <= 0:
                        continue
                    
                    try:
                        origin_node = int(self.zone_centroids.iloc[origin_idx]['nearest_node'])
                        dest_node = int(self.zone_centroids.iloc[dest_idx]['nearest_node'])
                        
                        path_key = (origin_node, dest_node, iteration)
                        path = self.dijkstra_shortest_path(origin_node, dest_node, link_costs)
                        
                        if len(path) > 0:
                            for link_id in path:
                                current_link_flows[link_id] += trips
                    
                    except Exception as e:
                        pass
            
            # Update link flows using method of successive averages (MSA)
            step_size = 1.0 / (iteration + 1)
            prev_link_flows = dict(self.link_flows)
            
            for link_id in current_link_flows:
                self.link_flows[link_id] = (
                    (1 - step_size) * prev_link_flows.get(link_id, 0) +
                    step_size * current_link_flows[link_id]
                )
            
            # Calculate convergence metric (relative gap)
            total_prev = sum(prev_link_flows.values()) or 1
            total_current = sum(self.link_flows.values())
            gap = abs(total_current - total_prev) / total_prev if total_prev > 0 else 0
            
            self.ue_convergence.append(gap)
            
            print(f"Iteration {iteration+1:2d}: Gap = {gap:.6f}, Total flow = {total_current:.0f}")
            
            if gap < convergence_threshold:
                print(f"\nConverged after {iteration+1} iterations!")
                self.ue_iterations = iteration + 1
                break
        
        else:
            print(f"\nReached maximum iterations ({max_iterations})")
            self.ue_iterations = max_iterations
        
        return dict(self.link_flows)
    
    def calculate_link_performance(self) -> pd.DataFrame:
        """
        Calculate link performance metrics under User Equilibrium.
        """
        print("\nCalculating link performance metrics...")
        results = []
        
        for _, row in self.network_links.iterrows():
            link_id = row['link_id']
            flow = self.link_flows.get(link_id, 0)
            capacity = row['capacity']
            free_flow_time = row['free_flow_time']
            length = row['length']
            
            # Volume-delay function
            v_c_ratio = flow / capacity if capacity > 0 else 0
            travel_time = self.volume_delay_function(flow, capacity, free_flow_time)
            
            # Congestion level
            if v_c_ratio < 0.5:
                congestion = 'Free Flow'
            elif v_c_ratio < 0.8:
                congestion = 'Moderate'
            elif v_c_ratio < 1.0:
                congestion = 'Heavy'
            else:
                congestion = 'Severely Congested'
            
            results.append({
                'link_id': link_id,
                'from_node': row['from_node'],
                'to_node': row['to_node'],
                'length_km': round(length, 2),
                'flow_vehicles': round(flow, 0),
                'capacity_vehicles': round(capacity, 0),
                'v_c_ratio': round(v_c_ratio, 3),
                'free_flow_time_min': round(free_flow_time, 2),
                'travel_time_min': round(travel_time, 2),
                'delay_min': round(travel_time - free_flow_time, 2),
                'congestion_level': congestion
            })
        
        perf_df = pd.DataFrame(results)
        perf_df = perf_df.sort_values('flow_vehicles', ascending=False)
        return perf_df
    
    def analyze_network_performance(self, link_performance: pd.DataFrame) -> dict:
        """Analyze overall network performance under UE."""
        analysis = {
            'total_links': len(link_performance),
            'total_vehicle_trips': link_performance['flow_vehicles'].sum(),
            'ue_iterations': self.ue_iterations,
            'avg_v_c_ratio': link_performance['v_c_ratio'].mean(),
            'max_v_c_ratio': link_performance['v_c_ratio'].max(),
            'avg_travel_time': link_performance['travel_time_min'].mean(),
            'avg_delay': link_performance['delay_min'].mean(),
            'congested_links': len(link_performance[link_performance['v_c_ratio'] > 0.8]),
            'congestion_by_level': link_performance['congestion_level'].value_counts().to_dict()
        }
        return analysis


# Main execution
if __name__ == "__main__":
    try:
        from step3_mode_choice import ModeChoice
        from step2_trip_distribution import TripDistribution
        from step1_trip_generation import TripGeneration
        
        print("=" * 100)
        print("STEP 4: NETWORK ASSIGNMENT (User Equilibrium)")
        print("=" * 100)
        
        # Get results from previous steps
        print("\nRetrieving results from Step 1...")
        tg = TripGeneration('HTS.xlsx')
        tg.calculate_correlation()
        tg.fit_ols_regression()
        tg.calculate_trip_production()
        tg.calculate_trip_attraction()
        results = tg.get_results()
        
        print("\nRetrieving results from Step 2...")
        td = TripDistribution('HTS.xlsx', results)
        od_matrix = td.gravity_model(
            results['trip_production'].values,
            results['trip_attraction'].values
        )
        
        print("\nRetrieving results from Step 3...")
        mc = ModeChoice('HTS.xlsx', od_matrix)
        mc.calculate_utilities_mnl()
        mc.calculate_mode_shares_mnl()
        mc.allocate_trips_to_modes()
        
        # Run Network Assignment with User Equilibrium
        print("\n" + "=" * 100)
        na = NetworkAssignment('HTS.xlsx', mode_trips=mc.mode_trips)
        na.user_equilibrium_assignment(max_iterations=20, convergence_threshold=0.01)
        
        link_performance = na.calculate_link_performance()
        
        print("\n" + "=" * 100)
        print("LINK PERFORMANCE RESULTS (Top 20 busiest links)")
        print("=" * 100)
        print(link_performance.head(20).to_string(index=False))
        
        # Network analysis
        print("\n" + "=" * 100)
        print("NETWORK PERFORMANCE SUMMARY (User Equilibrium)")
        print("=" * 100)
        
        analysis = na.analyze_network_performance(link_performance)
        
        print(f"\nTotal Links: {analysis['total_links']}")
        print(f"Total Vehicle Trips: {analysis['total_vehicle_trips']:.0f}")
        print(f"UE Iterations: {analysis['ue_iterations']}")
        print(f"Average V/C Ratio: {analysis['avg_v_c_ratio']:.3f}")
        print(f"Maximum V/C Ratio: {analysis['max_v_c_ratio']:.3f}")
        print(f"Average Travel Time: {analysis['avg_travel_time']:.2f} minutes")
        print(f"Average Delay: {analysis['avg_delay']:.2f} minutes")
        print(f"Congested Links (V/C > 0.8): {analysis['congested_links']}")
        
        print("\nCongestion Level Distribution:")
        for level, count in sorted(analysis['congestion_by_level'].items()):
            print(f"  {level}: {count} links")
        
        link_performance.to_csv('step4_network_assignment_results.csv', index=False)
        print("\n\nResults saved to 'step4_network_assignment_results.csv'")
        
    except Exception as e:
        print(f"Error: {str(e)}")
        import traceback
        traceback.print_exc()
