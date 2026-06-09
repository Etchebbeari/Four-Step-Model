# Four-Step Highway Planning Model with HTS Data Integration

## Project Overview

This is a comprehensive transportation planning model that implements the **Four-Step Travel Demand Model** with advanced analytical methods:

1. **Trip Generation** - OLS Regression with Correlation Analysis
2. **Trip Distribution** - Gravity Model with distance decay
3. **Mode Choice** - Multinomial Logit (MNL) Model
4. **Network Assignment** - User Equilibrium (UE) with Volume-Delay Functions

## Data Source

- **HTS.xlsx** - Household Travel Survey data with zones: Ruhengeri, Kinigi, Zone 2
- Contains: demographics, employment, income, car ownership, transport modes, trip characteristics

## Installation

### Prerequisites
- Python 3.8+
- Ubuntu/Linux or any OS with Python

### Install Dependencies

```bash
pip install pandas numpy scipy scikit-learn matplotlib openpyxl
```

### Or use requirements.txt

```bash
pip install -r requirements.txt
```

## Quick Start

### Running All Steps Sequentially

```bash
# Step 1: Trip Generation
python step1_trip_generation.py

# Step 2: Trip Distribution
python step2_trip_distribution.py

# Step 3: Mode Choice
python step3_mode_choice.py

# Step 4: Network Assignment
python step4_network_assignment.py
```

## File Structure

```
Four-Step-Model/
├── step1_trip_generation.py          # OLS Regression + Correlation Analysis
├── step2_trip_distribution.py        # Gravity Model
├── step3_mode_choice.py              # Multinomial Logit
├── step4_network_assignment.py       # User Equilibrium Assignment
├── HTS.xlsx                          # Input data
├── requirements.txt                  # Python dependencies
└── README.md                         # This file
```

## Output Files

Each step generates a CSV file with results:

- `step1_trip_generation_results.csv`
- `step2_trip_distribution_results.csv`
- `step3_mode_choice_results.csv`
- `step4_network_assignment_results.csv`

## Step Details

### Step 1: Trip Generation Model

**Method**: Ordinary Least Squares (OLS) Regression

**Dependent Variable**: Number of Trips

**Independent Variables**:
- Population
- Households
- Employment
- Average Income
- Car Ownership
- Population Density

**Output**:
- Correlation matrix
- Regression coefficients
- R-squared and Adjusted R-squared
- Zone-level trip productions and attractions

```python
from step1_trip_generation import TripGeneration

tg = TripGeneration('HTS.xlsx')
tg.calculate_correlation()      # Correlation analysis
tg.fit_ols_regression()         # OLS regression with Number of Trips as dependent
tg.calculate_trip_production()  # Generate trip productions
tg.calculate_trip_attraction()  # Generate trip attractions
results = tg.get_results()
```

### Step 2: Trip Distribution Model

**Method**: Gravity Model with Furness Algorithm

**Model Equation**:
```
T_ij = P_i * A_j * F_ij * B_i * B_j
```

Where:
- T_ij = Trips from zone i to zone j
- P_i = Trip productions from zone i
- A_j = Trip attractions to zone j
- F_ij = Friction factor (distance decay)
- B_i, B_j = Balancing factors

**Output**:
- O-D trip matrix
- Distance matrix
- Friction factors
- HTS observed vs modeled patterns

```python
from step2_trip_distribution import TripDistribution

td = TripDistribution('HTS.xlsx', zones_data)
od_matrix = td.gravity_model(productions, attractions)
```

### Step 3: Mode Choice Model

**Method**: Multinomial Logit (MNL) Model

**Utility Function**:
```
V_m = ASC_m + β_time * Time_m + β_cost * Cost_m
```

**Choice Probability**:
```
P_m = exp(V_m) / Σ exp(V_k)
```

**Modes**:
- Public transport
- Private car
- Motorcycle
- Walking
- Bicycle

**Output**:
- Mode shares (HTS vs Model)
- Utility values for each mode
- Choice probabilities
- Trip allocation by mode

```python
from step3_mode_choice import ModeChoice

mc = ModeChoice('HTS.xlsx', od_matrix)
mc.calculate_utilities_mnl()       # Calculate utilities
mc.calculate_mode_shares_mnl()     # Calculate choice probabilities
mc.allocate_trips_to_modes()       # Allocate trips
summary = mc.get_mode_summary()
```

### Step 4: Network Assignment Model

**Method**: User Equilibrium (UE) with Method of Successive Averages (MSA)

**Volume-Delay Function (BPR)**:
```
Travel Time = FFT * (1 + 0.15 * (V/C)^4)
```

Where:
- FFT = Free flow travel time
- V = Link volume
- C = Link capacity

**Key Features**:
- Iterative shortest path assignment
- Convergence monitoring
- Congestion levels classification
- Link performance metrics

**Congestion Levels**:
- Free Flow: V/C < 0.5
- Moderate: 0.5 ≤ V/C < 0.8
- Heavy: 0.8 ≤ V/C < 1.0
- Severely Congested: V/C ≥ 1.0

**Output**:
- Link flows and costs
- Travel times and delays
- Congestion analysis
- Network performance summary

```python
from step4_network_assignment import NetworkAssignment

na = NetworkAssignment('HTS.xlsx', mode_trips=mode_trips)
na.user_equilibrium_assignment(max_iterations=20, convergence_threshold=0.01)
link_performance = na.calculate_link_performance()
```

## Example Output

### Step 1: Correlation with Trips
```
Correlation with Total Trips (Dependent Variable):
total_trips:              1.0000
employment:               0.8543
avg_income:               0.7234
population:               0.6891
household_members:        0.5432
avg_household_size:       0.4321
car_ownership:            0.3456
population_density:       0.2345
```

### Step 1: OLS Regression
```
Regression Results:
  R-squared: 0.8234
  Adjusted R-squared: 0.7891
  RMSE: 12.34
  Intercept: 5.6789

Regression Coefficients (Standardized):
  employment:              25.4567
  avg_income:              0.0234
  population:              2.3456
  car_ownership:           15.6789
```

### Step 3: Mode Choice Results
```
Mode Shares: HTS vs Model
Mode                HTS Share        Model Share
Public transport         28.5%            25.3%
Private car              45.2%            48.7%
Motorcycle               18.3%            19.2%
Walking                   6.2%             5.1%
Bicycle                   1.8%             1.7%
```

### Step 4: Link Performance
```
Link Performance (Top 5 busiest):
link_id  flow  capacity  v_c_ratio  travel_time  congestion_level
   45    1250    1500     0.833      18.5 min    Heavy
   32    980     1500     0.653      11.2 min    Moderate
   67    850     2000     0.425       7.3 min    Free Flow
   18    620     1200     0.517       8.9 min    Moderate
   55    580     1500     0.387       6.8 min    Free Flow
```

## Mathematical Framework

### Trip Generation (Step 1)

**Linear Regression Model**:
```
Trips_i = β_0 + β_1*Population_i + β_2*Employment_i + ... + ε_i
```

**Correlation Coefficient**:
```
r_xy = Σ(x_i - x̄)(y_i - ȳ) / √[Σ(x_i - x̄)² * Σ(y_i - ȳ)²]
```

### Trip Distribution (Step 2)

**Gravity Model**:
```
T_ij = k * P_i^α * A_j^β * d_ij^γ
```

Or with friction factors:
```
T_ij = P_i * A_j * F_ij
```

**Distance Decay (Friction Factor)**:
```
F_ij = d_ij^γ  (typically γ = -2)
```

### Mode Choice (Step 3)

**Multinomial Logit**:
```
P_m = exp(V_m) / Σ_k exp(V_k)
```

**Utility**:
```
V_m = ASC_m + Σ β_n * X_nm
```

### Network Assignment (Step 4)

**User Equilibrium Condition**:
```
All used paths from i to j have equal cost
Unused paths have cost ≥ used path cost
```

**BPR Function**:
```
t_a(v_a) = t_0^a * [1 + 0.15 * (v_a/c_a)^4]
```

**Method of Successive Averages (MSA)**:
```
f^(n) = f^(n-1) + (1/n) * (f^(s,n) - f^(n-1))
```

Where f^(s,n) is the shortest path flow in iteration n

## Data Requirements

### HTS.xlsx Columns

**Household Information**:
- Gender
- Status (Marital Status)
- Zones
- Household Size
- Employment Status
- Income
- Car Ownership
- Population Density

**Person Information**:
- Age [Father, Mother, Child 1-5, Another Member]
- Occupations [Father, Mother, Child 1-5, Another Member]

**Trip Information**:
- Origin
- Destination [Father, Mother, Child 1-5, Another Member]
- Transport Mode
- Number Of Trips
- Duration (minutes)
- Cost (currency units)

## Advanced Features

### 1. Correlation Analysis
- Pearson correlation coefficients
- Correlation matrix visualization
- Identifies key variables affecting trips

### 2. OLS Regression
- Standard errors and t-statistics
- R-squared and Adjusted R-squared
- Residual analysis
- Standardized coefficients

### 3. Multinomial Logit
- Choice probability calculation
- Alternative specific constants (ASC)
- Sensitivity analysis
- Elasticity measures

### 4. User Equilibrium
- Iterative shortest path assignment
- Convergence monitoring
- Relative gap calculation
- Method of Successive Averages (MSA)

## Interpretation Guidelines

### R-squared
- 0.7 - 0.9: Very good fit
- 0.5 - 0.7: Good fit
- 0.3 - 0.5: Moderate fit
- < 0.3: Poor fit

### V/C Ratio
- < 0.5: Uncongested
- 0.5 - 0.8: Approaching capacity
- 0.8 - 1.0: Congested
- > 1.0: Oversaturated

### Mode Choice Probability
- High probability: Attractive alternative
- Low probability: Unattractive alternative
- Similar probabilities: Strong competition

## Troubleshooting

### Common Issues

**1. FileNotFoundError: HTS.xlsx**
```
Solution: Ensure HTS.xlsx is in the same directory as the scripts
```

**2. Column name errors**
```
Solution: Verify all column names match exactly (case-sensitive)
```

**3. Memory error for large datasets**
```
Solution: Process data in chunks or reduce network size
```

**4. No convergence in UE assignment**
```
Solution: Increase max_iterations or adjust convergence_threshold
```

## Performance Tips

1. **Vectorization**: Use NumPy operations instead of loops
2. **Memory**: Use appropriate data types (float32 vs float64)
3. **Parallel Processing**: Use multiprocessing for large O-D pairs
4. **Caching**: Cache shortest paths to avoid recalculation

## References

1. **Trip Generation**:
   - Ortúzar, J. d. D., & Willumsen, L. G. (2011). Modelling Transport

2. **Gravity Model**:
   - Wilson, A. G. (1971). A family of spatial interaction models

3. **Multinomial Logit**:
   - McFadden, D. (1974). Conditional logit analysis

4. **Network Assignment**:
   - Wardrop, J. G. (1952). Some theoretical aspects of road traffic research
   - Frank, M., & Wolfe, P. (1956). An algorithm for quadratic programming

## Author

Ishimwe Francois Xavier (Etchebbeari)

## License

MIT License

## Contact

For questions or issues, please create an issue on GitHub.

---

**Last Updated**: June 9, 2026
**Python Version**: 3.8+
**Required Libraries**: pandas, numpy, scipy, scikit-learn
