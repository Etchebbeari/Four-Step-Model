#!/bin/bash

# Installation script for Four-Step Highway Planning Model

echo "====================================="
echo "Four-Step Model Setup"
echo "====================================="

echo ""
echo "1. Checking Python version..."
python3 --version

echo ""
echo "2. Installing required packages..."
pip install -r requirements.txt

echo ""
echo "3. Verifying installation..."
python3 -c "import pandas; import numpy; import scipy; import sklearn; print('All packages installed successfully!')"

echo ""
echo "4. You can now run the model:"
echo "   python3 step1_trip_generation.py"
echo "   python3 step2_trip_distribution.py"
echo "   python3 step3_mode_choice.py"
echo "   python3 step4_network_assignment.py"
echo ""
echo "Setup complete!"
