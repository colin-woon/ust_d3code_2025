#!/bin/bash

# QuantumBaes Backend Setup Script
# Run this to quickly set up the backend for your hackathon

echo "🚀 Setting up QuantumBaes Backend..."

# Create backend directory if it doesn't exist
cd backend 2>/dev/null || { echo "❌ Please run this from the project root directory"; exit 1; }

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 is required but not installed."
    exit 1
fi

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "📦 Creating Python virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "🔧 Activating virtual environment..."
source venv/bin/activate

# Install requirements
echo "📥 Installing Python packages..."
pip install -r requirements.txt

# Create models directory
echo "📁 Creating models directory..."
mkdir -p models

# Check if models exist
echo "🔍 Checking for model files..."
if [ ! -f "models/classical_model.pt" ] && [ ! -f "models/quantum_model.pt" ]; then
    echo "⚠️  No model files found in models/ directory"
    echo "   The backend will run in demo mode until you add your .pt files"
    echo ""
    echo "📝 To add your models:"
    echo "   1. Copy your .pt files to backend/models/"
    echo "   2. Update the paths in backend/config.yaml"
    echo ""
fi

echo "✅ Backend setup complete!"
echo ""
echo "🌟 To start the backend server:"
echo "   cd backend"
echo "   source venv/bin/activate  # (if not already activated)"
echo "   python app.py"
echo ""
echo "🌐 The API will be available at: http://localhost:5000"
echo "📊 Health check: curl http://localhost:5000/"
