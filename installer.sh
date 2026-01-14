#!/bin/bash

set -e

CONDA_INSTALL_PATH=/p/project1/hai_1121/workspace_timo/Conda    ## adjust 
ENV_FILE="./environment.yaml"         ## replace

echo "Installing Conda at $CONDA_INSTALL_PATH"

INSTALLER_SCRIPT="Miniforge3-Linux-x86_64.sh"
wget -q https://github.com/conda-forge/miniforge/releases/latest/download/$INSTALLER_SCRIPT

echo "Running non-interactive install..."
bash "$INSTALLER_SCRIPT" -b -p "$CONDA_INSTALL_PATH"

echo "Cleaning up installer..."
rm "$INSTALLER_SCRIPT"

echo "Recreating 'resshift_copy' environment in Conda..."
"$CONDA_INSTALL_PATH/bin/conda" env create -f "$ENV_FILE"

echo "To use the new installation, run: source ~/.bashrc"