#!/usr/bin/env python3
"""
Automated Setup Script
Installs and configures all dependencies for the fiction element analysis framework
"""

import subprocess
import sys
import os
from pathlib import Path


def print_header(text):
    """Print formatted header"""
    print("\n" + "="*80)
    print(text)
    print("="*80 + "\n")


def print_step(step_num, text):
    """Print step information"""
    print(f"\n{step_num}. {text}")
    print("─" * 70)


def run_command(cmd, description, check=True):
    """Run a command and handle errors"""
    print(f"   Running: {' '.join(cmd)}")
    try:
        result = subprocess.run(
            cmd,
            check=check,
            capture_output=True,
            text=True
        )
        if result.stdout:
            print(f"   ✓ {description}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"   ✗ Error: {e}")
        if e.stderr:
            print(f"   {e.stderr}")
        return False
    except Exception as e:
        print(f"   ✗ Unexpected error: {e}")
        return False


def check_python_version():
    """Check if Python version is sufficient"""
    print_step(1, "Checking Python version")
    
    version = sys.version_info
    print(f"   Current Python: {version.major}.{version.minor}.{version.micro}")
    
    if version.major < 3 or (version.major == 3 and version.minor < 9):
        print("   ✗ Python 3.9+ required")
        print("   Please upgrade Python: https://www.python.org/downloads/")
        return False
    
    print("   ✓ Python version is compatible")
    return True


def install_pip_packages():
    """Install required pip packages"""
    print_step(2, "Installing Python packages")
    
    packages = [
        "pandas>=2.0.0",
        "numpy>=1.24.0",
        "scipy>=1.10.0",
        "scikit-learn>=1.3.0",
        "spacy>=3.7.0",
        "sentence-transformers>=2.2.0",
        "nltk>=3.8.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
        "plotly>=5.14.0",
        "requests>=2.31.0",
        "tqdm>=4.65.0"
    ]
    
    print("   Installing core packages...")
    for package in packages:
        cmd = [sys.executable, "-m", "pip", "install", "-q", package]
        if not run_command(cmd, f"Installed {package.split('>=')[0]}", check=False):
            print(f"   ⚠ Warning: Could not install {package}")
    
    return True


def install_spacy_model():
    """Install spaCy transformer model"""
    print_step(3, "Installing spaCy transformer model")
    
    print("   Downloading en_core_web_trf (this may take a few minutes)...")
    cmd = [sys.executable, "-m", "spacy", "download", "en_core_web_trf"]
    
    if run_command(cmd, "spaCy model installed", check=False):
        return True
    else:
        print("   ⚠ Warning: Could not install spaCy model")
        print("   You can install it manually later:")
        print("   python -m spacy download en_core_web_trf")
        return False


def download_nltk_data():
    """Download required NLTK data"""
    print_step(4, "Downloading NLTK data")
    
    import nltk
    
    datasets = ['punkt', 'averaged_perceptron_tagger', 'wordnet', 'omw-1.4']
    
    for dataset in datasets:
        try:
            print(f"   Downloading {dataset}...")
            nltk.download(dataset, quiet=True)
            print(f"   ✓ {dataset}")
        except Exception as e:
            print(f"   ✗ Error downloading {dataset}: {e}")
    
    return True


def check_ollama():
    """Check if Ollama is installed (optional)"""
    print_step(5, "Checking Ollama (optional for LLM extraction)")
    
    try:
        result = subprocess.run(
            ["ollama", "--version"],
            capture_output=True,
            text=True,
            timeout=5
        )
        if result.returncode == 0:
            print(f"   ✓ Ollama installed: {result.stdout.strip()}")
            
            # Check if mistral model is installed
            result = subprocess.run(
                ["ollama", "list"],
                capture_output=True,
                text=True,
                timeout=5
            )
            if "mistral" in result.stdout.lower():
                print("   ✓ Mistral model found")
                return True
            else:
                print("   ⚠ Mistral model not found")
                print("   Install with: ollama pull mistral:7b-instruct")
                return False
        else:
            print("   ⚠ Ollama not found")
            print("   Install from: https://ollama.ai/")
            print("   Then run: ollama pull mistral:7b-instruct")
            return False
    except FileNotFoundError:
        print("   ⚠ Ollama not installed (optional)")
        print("   Install from: https://ollama.ai/")
        print("   LLM extraction will not be available without Ollama")
        return False
    except Exception as e:
        print(f"   ⚠ Could not check Ollama: {e}")
        return False


def create_directories():
    """Create necessary directories"""
    print_step(6, "Creating directory structure")
    
    dirs = [
        "results",
        "results/figures",
        "demo_results",
        "demo_results/figures",
        "data"
    ]
    
    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)
        print(f"   ✓ Created {dir_path}/")
    
    return True


def test_imports():
    """Test if all imports work"""
    print_step(7, "Testing imports")
    
    imports_to_test = [
        ("pandas", "Pandas"),
        ("numpy", "NumPy"),
        ("scipy", "SciPy"),
        ("sklearn", "scikit-learn"),
        ("spacy", "spaCy"),
        ("sentence_transformers", "Sentence-Transformers"),
        ("nltk", "NLTK"),
        ("matplotlib", "Matplotlib"),
        ("seaborn", "Seaborn"),
        ("plotly", "Plotly")
    ]
    
    all_success = True
    for module_name, display_name in imports_to_test:
        try:
            __import__(module_name)
            print(f"   ✓ {display_name}")
        except ImportError as e:
            print(f"   ✗ {display_name} failed: {e}")
            all_success = False
    
    return all_success


def run_quick_test():
    """Run a quick functionality test"""
    print_step(8, "Running functionality test")
    
    try:
        # Test statistical extractor
        print("   Testing statistical extraction...")
        from fiction_element_analysis import StatisticalExtractor
        extractor = StatisticalExtractor()
        test_text = "The old wooden table sat in the corner."
        results = extractor.extract_elements(test_text)
        print("   ✓ Statistical extraction working")
        
        # Test transformer extractor
        print("   Testing transformer extraction...")
        try:
            from fiction_element_analysis import TransformerExtractor
            extractor = TransformerExtractor()
            results = extractor.extract_elements(test_text)
            print("   ✓ Transformer extraction working")
        except Exception as e:
            print(f"   ⚠ Transformer extraction not available: {e}")
        
        # Test metrics
        print("   Testing metrics calculation...")
        from metrics_analysis import MetricsCalculator
        calc = MetricsCalculator()
        metrics = calc.calculate_extraction_metrics(
            ["table"], ["wooden table"], use_semantic=True
        )
        print(f"   ✓ Metrics working (F1={metrics['f1']:.2f})")
        
        return True
        
    except Exception as e:
        print(f"   ✗ Functionality test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Main setup function"""
    print_header("FICTION ELEMENT EXTRACTION ANALYSIS - SETUP")
    
    print("This script will install and configure all required dependencies.")
    print("Estimated time: 5-10 minutes")
    
    input("\nPress Enter to continue (Ctrl+C to cancel)...")
    
    # Run setup steps
    steps_passed = 0
    total_steps = 8
    
    if check_python_version():
        steps_passed += 1
    else:
        print("\n✗ Setup cannot continue without Python 3.9+")
        return False
    
    if install_pip_packages():
        steps_passed += 1
    
    if install_spacy_model():
        steps_passed += 1
    
    if download_nltk_data():
        steps_passed += 1
    
    if check_ollama():
        steps_passed += 1
        ollama_available = True
    else:
        ollama_available = False
    
    if create_directories():
        steps_passed += 1
    
    if test_imports():
        steps_passed += 1
    
    if run_quick_test():
        steps_passed += 1
    
    # Final summary
    print_header("SETUP COMPLETE")
    
    print(f"Status: {steps_passed}/{total_steps} steps completed\n")
    
    if steps_passed >= 7:  # Allow Ollama to be optional
        print("✓ Setup successful! You're ready to run the analysis.\n")
        
        print("Quick Start:")
        print("  1. Run demo:          python demo_quick_start.py")
        print("  2. Analyze your data: python main_analysis.py your_data.csv")
        
        if not ollama_available:
            print("\nNote: LLM extraction requires Ollama:")
            print("  1. Install Ollama: https://ollama.ai/")
            print("  2. Run: ollama pull mistral:7b-instruct")
            print("  3. Start server: ollama serve")
        
        print("\nDocumentation: See README.md for full instructions")
        print("="*80 + "\n")
        return True
    else:
        print("⚠ Setup completed with warnings. Check errors above.\n")
        print("You may need to manually install some dependencies.")
        print("See README.md for troubleshooting help.")
        print("="*80 + "\n")
        return False


if __name__ == "__main__":
    try:
        success = main()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n\n✗ Setup cancelled by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n✗ Setup failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
