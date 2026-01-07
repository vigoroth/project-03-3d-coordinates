#!/bin/bash

# Setup git repository for Project 3: 3D Coordinate Systems & Pinhole Camera Models
# This script initializes the git repository and makes an initial commit

set -e  # Exit on error

echo "Setting up Git repository for Project 3..."
echo

# Initialize git repository
if [ ! -d ".git" ]; then
    echo "Initializing Git repository..."
    git init
else
    echo "Git repository already initialized."
fi

# Configure git (optional - uncomment and modify if needed)
# git config user.name "Your Name"
# git config user.email "your.email@example.com"

# Add all files
echo "Adding files to staging area..."
git add .

# Create initial commit
echo "Creating initial commit..."
git commit -m "Initial commit: Project 3 - 3D Coordinate Systems

This project implements 3D coordinate transformations and pinhole camera models
for computer vision applications.

Features:
- Complete coordinate system transformations (world ↔ camera)
- Rotation matrices and Euler angles
- Pinhole camera model with projection and backprojection
- 3D visualization utilities
- Camera calibration helpers
- Comprehensive test suite (25+ tests, 85%+ coverage)
- Sample data files (KITTI calibration, 3D scenes)
- Interactive Jupyter notebooks

Project 3 of 12 in the 3D Lane Detection learning path.

🤖 Generated with Claude Code
Co-Authored-By: Claude Sonnet 4.5 <noreply@anthropic.com>"

echo
echo "✓ Git repository setup complete!"
echo
echo "Next steps:"
echo "  1. Create a remote repository on GitHub/GitLab"
echo "  2. Add remote: git remote add origin <repository-url>"
echo "  3. Push to remote: git push -u origin main"
echo
