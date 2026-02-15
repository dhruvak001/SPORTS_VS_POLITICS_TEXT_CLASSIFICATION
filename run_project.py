#!/usr/bin/env python3
"""
Complete Project Runner
Executes all steps of the Sports vs Politics Classification project
"""

import subprocess
import sys
from pathlib import Path


def run_step(step_name, command, description):
    """Run a project step"""
    print("\n" + "="*80)
    print(f"STEP: {step_name}")
    print(f"Description: {description}")
    print("="*80)
    
    result = subprocess.run(command, shell=True, capture_output=True, text=True)
    
    if result.returncode == 0:
        print(f"✅ {step_name} completed successfully")
        if result.stdout:
            print(result.stdout[:500])  # Show first 500 chars
    else:
        print(f"❌ {step_name} failed")
        if result.stderr:
            print(result.stderr[:500])
        return False
    
    return True


def main():
    """Run complete project pipeline"""
    
    print("""
╔══════════════════════════════════════════════════════════════════════════════╗
║                                                                              ║
║                SPORTS VS POLITICS TEXT CLASSIFICATION                        ║
║                    Complete Project Execution                                 ║
║                                                                              ║
╚══════════════════════════════════════════════════════════════════════════════╝
    """)
    
    # Change to project root
    project_root = Path(__file__).parent
    import os
    os.chdir(project_root)
    
    steps = [
        {
            "name": "1. Install Dependencies",
            "command": "pip install -q -r requirements.txt",
            "description": "Installing all required Python packages"
        },
        {
            "name": "2. Download NLTK Data",
            "command": "python -c \"import nltk; nltk.download('punkt', quiet=True); nltk.download('stopwords', quiet=True); nltk.download('wordnet', quiet=True); nltk.download('omw-1.4', quiet=True); print('NLTK data downloaded')\"",
            "description": "Downloading NLTK corpora for text processing"
        },
        {
            "name": "3. Data Collection",
            "command": "cd src && python data_loader.py",
            "description": "Loading 20newsgroups dataset and creating sports/politics subset"
        },
        {
            "name": "4. Text Preprocessing",
            "command": "cd src && python preprocessor.py",
            "description": "Testing text preprocessing pipeline"
        },
        {
            "name": "5. Feature Extraction",
            "command": "cd src && python feature_extractor.py",
            "description": "Creating BoW, TF-IDF, and N-gram features"
        },
    ]
    
    print("\n📋 Project Pipeline:")
    for i, step in enumerate(steps, 1):
        print(f"   {i}. {step['name']}")
    
    print("\n🚀 Starting execution...\n")
    
    for step in steps:
        success = run_step(step["name"], step["command"], step["description"])
        if not success:
            print(f"\n❌ Pipeline failed at: {step['name']}")
            print("Please fix the error and run again.")
            sys.exit(1)
    
    print("\n" + "="*80)
    print("✅ PROJECT SETUP COMPLETE!")
    print("="*80)
    
    print("\n📊 Next Steps:")
    print("1. Open Jupyter: jupyter notebook")
    print("2. Run notebooks in order:")
    print("   - notebooks/01_data_collection.ipynb")
    print("   - notebooks/02_eda.ipynb")
    print("   - notebooks/03_feature_engineering.ipynb")
    print("   - notebooks/04_model_training.ipynb")
    print("   - notebooks/05_evaluation.ipynb")
    print("   - notebooks/06_report_generation.ipynb")
    
    print("\n📁 Project Structure:")
    print("   data/         - Raw and processed datasets")
    print("   src/          - Core Python modules")
    print("   notebooks/    - Jupyter analysis notebooks")
    print("   models/       - Trained models")
    print("   results/      - Output figures and tables")
    print("   report/       - Final report")
    
    print("\n🎉 Ready to begin analysis!")


if __name__ == "__main__":
    main()
