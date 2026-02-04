# Complete Usage Guide: Fiction Element Extraction Analysis

## Table of Contents
1. [Installation & Setup](#installation--setup)
2. [Data Preparation](#data-preparation)
3. [Running the Analysis](#running-the-analysis)
4. [Understanding the Results](#understanding-the-results)
5. [Scientific Interpretation](#scientific-interpretation)
6. [Troubleshooting](#troubleshooting)
7. [Advanced Usage](#advanced-usage)

---

## Installation & Setup

### Quick Installation (Recommended)

```bash
# 1. Download all files to a directory
cd fiction-element-analysis

# 2. Run automated setup
python setup.py

# This will:
# - Install all Python packages
# - Download spaCy models
# - Download NLTK data
# - Check for Ollama (optional)
# - Create directory structure
# - Run functionality tests
```

### Manual Installation

```bash
# 1. Install Python packages
pip install -r requirements.txt

# 2. Download spaCy model
python -m spacy download en_core_web_trf

# 3. Download NLTK data
python -c "import nltk; nltk.download('punkt'); nltk.download('averaged_perceptron_tagger'); nltk.download('wordnet')"

# 4. (Optional) Install Ollama for LLM extraction
# Visit: https://ollama.ai/
# Then: ollama pull mistral:7b-instruct
```

---

## Data Preparation

### Required CSV Format

Your human annotation data must be in CSV format with these columns:

```csv
ResponseID,ParticipantID,SceneID,SceneName,ExtractionJSON,TopFiveJSON,ReflectionJSON
```

**Column Descriptions:**

- **ResponseID**: Unique identifier for each annotation
- **ParticipantID**: Participant identifier (e.g., P001, P002)
- **SceneID**: Scene identifier (e.g., S001, S002)
- **SceneName**: Human-readable scene name
- **ExtractionJSON**: JSON string with extracted elements (see format below)
- **TopFiveJSON**: (Optional) Top 5 most important elements
- **ReflectionJSON**: (Optional) Annotator comments

### ExtractionJSON Format

```json
{
  "Key Objects / Landmarks": [
    {
      "name": "gray sofa",
      "description": "Furniture against wall",
      "importance": 5
    }
  ],
  "Spatial Relationships & Layout": [
    {
      "description": "sofa against wall",
      "importance": 4
    }
  ],
  "Scene Type & Context": [
    {
      "description": "Living room",
      "importance": 5
    }
  ],
  "Lighting Conditions": [
    {
      "name": "lamp",
      "importance": 4
    }
  ],
  "Atmosphere / Weather / Emotional Tone": [
    {
      "description": "cozy",
      "importance": 3
    }
  ],
  "Descriptive Object Attributes (Color, Size, Texture)": [
    {
      "name": "gray",
      "importance": 2
    }
  ],
  "Characters / Entities": [
    {
      "name": "woman",
      "importance": 5
    }
  ]
}
```

### Importance Scale

Use 1-7 scale (or 1-5):
- **5-7**: Essential for scene understanding
- **3-4**: Important but not critical
- **1-2**: Minor details

### Adding Scene Text

Edit `main_analysis.py` and add your fiction passages:

```python
def load_scene_text(scene_name: str) -> str:
    scenes = {
        "Scene A - Indoor Living Room": """
The plush gray sofa stretched against the far wall...
        """,
        "Scene B - Outdoor Park": """
The ancient oak tree towered over the park bench...
        """,
        # Add all your scenes here
    }
    return scenes.get(scene_name, "")
```

---

## Running the Analysis

### Basic Usage

```bash
# Without LLM (faster, uses only Statistical + Transformer)
python main_analysis.py your_data.csv --no-llm

# With LLM (requires Ollama running)
ollama serve  # In separate terminal
python main_analysis.py your_data.csv

# Custom output directory
python main_analysis.py your_data.csv --output-dir ./my_results
```

### Running the Demo

```bash
# Quick demo with sample data
python demo_quick_start.py

# Metrics calculation demo
python demo_quick_start.py --metrics
```

### What Happens During Analysis

```
1. Loading human annotations from CSV
2. Initializing extraction methods (Statistical, Transformer, LLM)
3. For each scene:
   - Extract elements using all methods
   - Calculate extraction metrics (P/R/F1)
   - Calculate ranking correlation (Spearman's ρ)
   - Compare with human annotations
4. Aggregate results across all scenes
5. Calculate inter-rater reliability
6. Generate visualizations (10+ figures)
7. Create summary statistics table
8. Save detailed JSON results
```

Expected runtime:
- Without LLM: 2-5 minutes per scene
- With LLM: 5-10 minutes per scene

---

## Understanding the Results

### Output Files Structure

```
results/
├── detailed_results.json          # Full analysis data
├── summary_statistics.csv         # Table for papers
├── summary_statistics.tex         # LaTeX table
├── results_table.tex             # Publication table
└── figures/
    ├── fig1_precision_recall_f1.png
    ├── fig2_category_heatmap.png
    ├── fig3_ranking_correlation.png
    ├── fig4_element_counts.png
    ├── fig5_importance_dist.png
    ├── fig6_scatter_alignment.png
    ├── fig7_confusion_*.png
    └── interactive_dashboard.html
```

### Key Metrics Explained

#### 1. Precision, Recall, F1

**Precision** = "Of all elements the model extracted, how many were correct?"
- High precision = Few false positives
- Example: 0.80 means 80% of extracted elements match humans

**Recall** = "Of all elements humans identified, how many did the model find?"
- High recall = Few false negatives
- Example: 0.70 means model found 70% of human elements

**F1-Score** = Harmonic mean of precision and recall
- Balanced measure
- **Target**: F1 > 0.70 is good, > 0.80 is excellent

#### 2. Spearman's ρ (Ranking Correlation)

Measures correlation between human importance ratings and model scores.

- **ρ > 0.7**: Strong correlation (excellent)
- **ρ = 0.5-0.7**: Moderate correlation (good)
- **ρ < 0.5**: Weak correlation (needs improvement)
- **p < 0.05**: Statistically significant

**Example Interpretation:**
```
Spearman ρ = 0.62, p = 0.003
→ Moderate positive correlation
→ Statistically significant
→ Model's importance scores align moderately well with humans
```

#### 3. Inter-Rater Reliability

**Fleiss' Kappa** (categorical agreement):
- κ > 0.8: Almost perfect agreement
- κ = 0.6-0.8: Substantial agreement
- κ = 0.4-0.6: Moderate agreement
- κ < 0.4: Poor agreement

**Kendall's W** (ranking agreement):
- W > 0.7: Strong concordance
- W = 0.5-0.7: Moderate concordance
- W < 0.5: Weak concordance

**These establish the upper bound for model performance!**

---

## Scientific Interpretation

### Reading the Summary Table

```
Method       | Precision | Recall | F1   | Spearman ρ | p-value
------------ | --------- | ------ | ---- | ---------- | -------
Statistical  | 0.512     | 0.687  | 0.587| 0.423      | 0.012
Transformer  | 0.689     | 0.734  | 0.711| 0.547      | 0.003
LLM          | 0.654     | 0.712  | 0.681| 0.618      | 0.001
```

**What This Tells You:**

1. **Best Overall Performance**: Transformer (highest F1 = 0.711)
2. **Best Importance Alignment**: LLM (highest ρ = 0.618)
3. **Statistical Significance**: All methods significantly correlate (p < 0.05)
4. **Extraction-Importance Tradeoff**: 
   - Transformer finds elements accurately
   - LLM better understands their importance

### Interpreting the Heatmap

The category performance heatmap shows which method works best for each element type:

```
                    | Statistical | Transformer | LLM
Objects/Landmarks   | 0.52        | 0.71       | 0.64  ← Transformer best
Spatial Relations   | 0.48        | 0.58       | 0.62  ← LLM best
Lighting           | 0.61        | 0.69       | 0.73  ← LLM best
Atmosphere         | 0.38        | 0.52       | 0.69  ← LLM best (big gap!)
```

**Key Insight**: Use different methods for different element types!

### Statistical Significance Testing

When comparing methods, look for:

1. **Effect Size (Cohen's d)**:
   - d > 0.8: Large effect
   - d = 0.5-0.8: Medium effect
   - d < 0.5: Small effect

2. **Confidence Intervals**:
   - If CIs don't overlap → significant difference
   - Wider CI → more uncertainty

3. **Multiple Comparisons**:
   - Use Bonferroni correction
   - Adjusted α = 0.05 / number_of_tests

### Writing Results for Your Paper

**Example Results Section:**

"Inter-rater reliability demonstrated substantial agreement (Fleiss' κ = 0.68, 95% CI [0.61, 0.75]), establishing human consistency. LLM methods achieved the highest correlation with human importance judgments (ρ = 0.62, p < 0.001), significantly outperforming statistical methods (ρ = 0.42; z = 2.87, p = 0.004, d = 0.73). However, transformer methods demonstrated superior precision for concrete entity extraction (F1 = 0.71 vs. LLM F1 = 0.64; t(27) = 3.12, p = 0.004, d = 0.59), while LLMs excelled at atmospheric descriptor identification (F1 = 0.69 vs. Transformer F1 = 0.52; t(27) = 4.23, p < 0.001, d = 0.81)."

---

## Troubleshooting

### Common Issues & Solutions

#### 1. "spaCy model not found"

```bash
# Solution:
python -m spacy download en_core_web_trf

# Verify:
python -c "import spacy; nlp = spacy.load('en_core_web_trf'); print('OK')"
```

#### 2. "NLTK data not found"

```python
# Run in Python:
import nltk
nltk.download('punkt')
nltk.download('averaged_perceptron_tagger')
nltk.download('wordnet')
nltk.download('omw-1.4')
```

#### 3. "LLM connection error"

```bash
# Check Ollama is running:
curl http://localhost:11434/api/generate

# If not running:
ollama serve  # In separate terminal

# Check model is installed:
ollama list

# If mistral not listed:
ollama pull mistral:7b-instruct
```

#### 4. "Low F1 scores across all methods"

Possible causes:
- **Scene text doesn't match annotations**: Verify text in `load_scene_text()`
- **JSON formatting errors**: Validate ExtractionJSON structure
- **Semantic threshold too strict**: Lower threshold in `MetricsCalculator(semantic_threshold=0.75)`
- **Importance scale mismatch**: Ensure 1-5 or 1-7 scale consistently

#### 5. "Memory errors"

```bash
# Use CPU-only mode (automatic fallback)
# Or disable LLM:
python main_analysis.py data.csv --no-llm
```

#### 6. "No correlation between methods"

Check:
- Are importance ratings on consistent scale?
- Do scene names match between CSV and `load_scene_text()`?
- Are element names reasonably spelled?

### Debugging Tips

```python
# Test individual components:

# 1. Test data loading
from metrics_analysis import ElementComparator
comp = ElementComparator()
df = comp.load_human_data('your_data.csv')
print(df.head())

# 2. Test extraction
from fiction_element_analysis import StatisticalExtractor
ext = StatisticalExtractor()
text = "The old table sat in the corner."
results = ext.extract_elements(text)
print(results)

# 3. Test metrics
from metrics_analysis import MetricsCalculator
calc = MetricsCalculator()
metrics = calc.calculate_extraction_metrics(
    ["table"], ["old table"], use_semantic=True
)
print(f"F1: {metrics['f1']}")
```

---

## Advanced Usage

### Custom Semantic Threshold

```python
from metrics_analysis import MetricsCalculator

# Default: 0.85 (strict matching)
calc = MetricsCalculator(semantic_threshold=0.85)

# More lenient: 0.75
calc = MetricsCalculator(semantic_threshold=0.75)

# Exact matching only: 0.99
calc = MetricsCalculator(semantic_threshold=0.99)
```

### Adding New Element Categories

Edit all three extractor classes:

```python
# In StatisticalExtractor, TransformerExtractor, LLMExtractor
def extract_elements(self, text: str) -> Dict[str, List[Dict]]:
    elements = {
        # ... existing categories ...
        "New Category Name": [],  # Add here
    }
    
    # Add extraction logic for new category
    ...
```

### Batch Processing Multiple Files

```python
import glob
import os

csv_files = glob.glob("data/*.csv")

for csv_file in csv_files:
    output_dir = f"results/{os.path.basename(csv_file).replace('.csv', '')}"
    
    os.system(f"python main_analysis.py {csv_file} --output-dir {output_dir}")
```

### Exporting for Statistical Software

```python
import pandas as pd
import json

# Load results
with open('results/detailed_results.json', 'r') as f:
    results = json.load(f)

# Convert to flat dataframe for R/SPSS
data = []
for method_name, method_data in results['aggregated_results']['methods'].items():
    row = {
        'Method': method_name,
        'Precision': method_data['overall_metrics']['precision'],
        'Recall': method_data['overall_metrics']['recall'],
        'F1': method_data['overall_metrics']['f1'],
        'Spearman_rho': method_data['ranking_correlation']['spearman_rho'],
        'p_value': method_data['ranking_correlation']['spearman_pvalue']
    }
    data.append(row)

df = pd.DataFrame(data)

# Export for R
df.to_csv('results/data_for_r.csv', index=False)

# Export for SPSS
df.to_excel('results/data_for_spss.xlsx', index=False)
```

### Creating Custom Visualizations

```python
from visualizations import ResultVisualizer
import matplotlib.pyplot as plt

viz = ResultVisualizer(output_dir="./custom_figs")

# Load your results
with open('results/detailed_results.json', 'r') as f:
    results = json.load(f)

# Create custom plot
fig, ax = plt.subplots(figsize=(10, 6))

methods = list(results['methods'].keys())
f1_scores = [results['methods'][m]['overall_metrics']['f1'] for m in methods]

ax.bar(methods, f1_scores)
ax.set_ylabel('F1-Score')
ax.set_title('Custom Analysis')

plt.savefig('custom_figs/my_plot.png', dpi=300)
```

### Running Without Graphics (Server Mode)

```python
# Add at top of main_analysis.py:
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend

# Then run normally:
python main_analysis.py data.csv
```

---

## Performance Optimization

### Speed Tips

1. **Disable LLM for faster processing**:
   ```bash
   python main_analysis.py data.csv --no-llm
   ```

2. **Use smaller spaCy model**:
   ```python
   # In TransformerExtractor.__init__():
   self.nlp = spacy.load("en_core_web_sm")  # Faster but less accurate
   ```

3. **Reduce passages for testing**:
   - Start with 1-2 passages to verify pipeline
   - Run full analysis once verified

4. **Parallel processing**:
   ```python
   # Process multiple scenes in parallel
   from multiprocessing import Pool
   
   with Pool(4) as pool:
       results = pool.map(process_scene, scenes)
   ```

### Quality Tips

1. **Increase semantic threshold** for stricter matching:
   ```python
   calc = MetricsCalculator(semantic_threshold=0.90)
   ```

2. **Multiple human annotators** improve reliability:
   - Aim for 3+ annotators per passage
   - Higher Fleiss' κ = more reliable gold standard

3. **Balanced importance ratings**:
   - Avoid rating everything as 5
   - Use full 1-7 scale
   - Provide clear rating guidelines

---

## Citation & Attribution

If you use this code in your research:

```bibtex
@misc{fiction_element_analysis_2024,
  title={Fiction Element Extraction Analysis Framework},
  author={Your Name},
  year={2024},
  howpublished={\url{https://your-repo-url}},
  note={Analysis framework for comparing automated fiction element extraction with human annotations}
}
```

Dependencies to cite:
- spaCy (Honnibal et al., 2020)
- Sentence-Transformers (Reimers & Gurevych, 2019)
- scikit-learn (Pedregosa et al., 2011)

---

## Support & Contact

For questions, issues, or contributions:
- GitHub Issues: [your-repo]/issues
- Email: your.email@example.com
- Documentation: See README.md and PAPER_TEMPLATE.md

---

**Last Updated**: February 2026
**Version**: 1.0.0
**License**: MIT
