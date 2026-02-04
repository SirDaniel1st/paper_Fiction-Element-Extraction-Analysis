"""
Quick Demo Script
Demonstrates the analysis pipeline with sample data
"""

import pandas as pd
import json
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fiction_element_analysis import StatisticalExtractor, TransformerExtractor
from metrics_analysis import ElementComparator, MetricsCalculator
from visualizations import ResultVisualizer


def create_sample_data():
    """Create sample CSV data based on the example provided"""
    
    # Sample fiction passage
    scene_text = """The plush gray sofa stretched against the far wall, a low wooden coffee table 
positioned before it with an open book and a half-finished cup of herbal tea beside a small vase 
of yellow daisies. A tall bookshelf reached almost to the ceiling, its shelves stacked with framed 
photographs and dusty souvenirs from forgotten trips. The large window to the left was floor to 
ceiling, revealing distant neighboring buildings whose façades glowed with pale orange streetlights, 
a dim halo barely competing with the soft interior glow of a single lamp casting a gentle warmth 
across the woven rug and muted teal walls. Above the sofa hung an abstract painting—swirls of blues 
and greens—that lent the space a contemporary yet inviting feel, as if the room itself held its 
breath in quiet comfort. Evening twilight pressed against the glass, creating an atmosphere of 
solitude and reflection."""
    
    # Sample human annotation (from the CSV you provided)
    extraction_json = {
        "Key Objects / Landmarks": [
            {"name": "Plush gray sofa", "description": "Furniture against far wall", "importance": 5},
            {"name": "Low wooden coffee table", "description": "Table in front of sofa", "importance": 5},
            {"name": "Tall bookshelf", "description": "Reaches almost to ceiling", "importance": 5},
            {"name": "Large window", "description": "Floor to ceiling, reveals neighboring buildings", "importance": 5},
            {"name": "Abstract painting", "description": "Swirls of blues and greens above sofa", "importance": 3}
        ],
        "Spatial Relationships & Layout": [
            {"description": "Sofa against far wall, coffee table in front", "importance": 5},
            {"description": "Windows to the left of sofa, bookshelf across from it", "importance": 5},
            {"description": "Coffee table with book and tea beside vase of daisies", "importance": 3}
        ],
        "Scene Type & Context": [
            {"description": "Indoor scene", "importance": 5},
            {"description": "Living room setting", "importance": 5},
            {"description": "Evening twilight", "importance": 3}
        ],
        "Major Scene Attributes": [
            {"description": "Muted teal walls", "importance": 5},
            {"description": "Woven rug", "importance": 3},
            {"description": "Contemporary atmosphere", "importance": 3}
        ],
        "Lighting Conditions": [
            {"name": "Single lamp", "description": "Casting gentle, warm glow", "importance": 5},
            {"name": "Pale orange streetlights", "description": "Provide dim halo", "importance": 3},
            {"description": "Soft interior lighting", "importance": 5},
            {"description": "Competing light sources", "importance": 3}
        ],
        "Atmosphere / Weather / Emotional Tone": [
            {"description": "Quiet comfort", "importance": 5},
            {"description": "Inviting", "importance": 5}
        ],
        "Descriptive Object Attributes (Color, Size, Texture)": [
            {"name": "Open book", "description": "None specified", "importance": 1},
            {"name": "Plush gray sofa", "description": "Gray color, undefined size, plush texture", "importance": 3},
            {"name": "Small vase of daisies", "description": "Yellow flowers in a small vase", "importance": 3}
        ],
        "Minor Props & Decorative Details": [
            {"name": "Open book", "description": "On coffee table", "importance": 1},
            {"name": "Herbal tea", "description": "In half-finished cup beside book", "importance": 1},
            {"name": "Framed photographs and souvenirs", "description": "Scattered on bookshelf", "importance": 1}
        ],
        "Characters / Entities": ["None present"]
    }
    
    return scene_text, extraction_json


def run_demo():
    """Run a quick demonstration of the analysis"""
    
    print("\n" + "="*80)
    print("FICTION ELEMENT EXTRACTION - QUICK DEMO")
    print("="*80 + "\n")
    
    # Create sample data
    print("1. Loading sample data...")
    scene_text, human_annotation = create_sample_data()
    print(f"   ✓ Loaded living room scene ({len(scene_text)} characters)")
    print(f"   ✓ Loaded human annotations with {len(human_annotation)} categories")
    
    # Initialize extractors
    print("\n2. Initializing extraction methods...")
    
    print("   ├─ Statistical (TF-IDF + Rules)")
    statistical = StatisticalExtractor()
    
    print("   └─ Transformer (spaCy RoBERTa)")
    try:
        transformer = TransformerExtractor()
        print("      ✓ Transformer model loaded successfully")
    except Exception as e:
        print(f"      ✗ Could not load transformer: {e}")
        print("      Run: python -m spacy download en_core_web_trf")
        transformer = None
    
    extractors = [statistical]
    if transformer:
        extractors.append(transformer)
    
    # Run extraction
    print("\n3. Extracting elements from text...")
    
    print("\n   Statistical Method:")
    stat_results = statistical.extract_elements(scene_text)
    stat_rankings = statistical.rank_elements(stat_results)
    print(f"   ├─ Extracted {sum(len(v) for v in stat_results.values())} elements")
    print(f"   └─ Top 3: {', '.join([name for name, _ in stat_rankings[:3]])}")
    
    if transformer:
        print("\n   Transformer Method:")
        trans_results = transformer.extract_elements(scene_text)
        trans_rankings = transformer.rank_elements(trans_results)
        print(f"   ├─ Extracted {sum(len(v) for v in trans_results.values())} elements")
        print(f"   └─ Top 3: {', '.join([name for name, _ in trans_rankings[:3]])}")
    
    # Compare with human
    print("\n4. Comparing with human annotations...")
    comparator = ElementComparator()
    
    results = comparator.compare_methods(
        scene_text=scene_text,
        human_data=human_annotation,
        extractors=extractors
    )
    
    # Display metrics
    print("\n" + "─"*80)
    print("RESULTS SUMMARY")
    print("─"*80 + "\n")
    
    for method_name, method_data in results['methods'].items():
        overall = method_data['overall_metrics']
        corr = method_data['ranking_correlation']
        
        print(f"{method_name}:")
        print(f"  Extraction Metrics:")
        print(f"    • Precision: {overall['precision']:.3f}")
        print(f"    • Recall:    {overall['recall']:.3f}")
        print(f"    • F1-Score:  {overall['f1']:.3f}")
        print(f"  Ranking Correlation:")
        print(f"    • Spearman's ρ: {corr['spearman_rho']:.3f} (p={corr['spearman_pvalue']:.4f})")
        print(f"    • Elements aligned: {corr['num_aligned']}/{len(results['human_rankings'])}")
        
        # Interpretation
        if corr['spearman_rho'] >= 0.5:
            print(f"  ✓ Moderate-to-high correlation with human judgments")
        else:
            print(f"  ⚠ Below moderate correlation threshold (ρ < 0.5)")
        
        print()
    
    # Generate visualizations
    print("5. Generating visualizations...")
    visualizer = ResultVisualizer(output_dir="./demo_results/figures")
    
    print("   ├─ Precision-Recall-F1 chart")
    visualizer.plot_precision_recall_f1_comparison(results)
    
    print("   ├─ Ranking correlation plot")
    visualizer.plot_ranking_correlation(results)
    
    print("   ├─ Element count comparison")
    visualizer.plot_extraction_count_comparison(results)
    
    print("   └─ Summary statistics table")
    summary_df = visualizer.generate_summary_table(results)
    
    # Save results
    print("\n6. Saving detailed results...")
    os.makedirs("./demo_results", exist_ok=True)
    
    with open("./demo_results/analysis_results.json", 'w') as f:
        # Convert to serializable format
        serializable_results = {
            'scene_text': results['scene_text'],
            'methods': {}
        }
        for method_name, method_data in results['methods'].items():
            serializable_results['methods'][method_name] = {
                'overall_metrics': {k: float(v) if isinstance(v, (int, float)) else v 
                                  for k, v in method_data['overall_metrics'].items()},
                'ranking_correlation': {k: float(v) if isinstance(v, (int, float)) else v 
                                      for k, v in method_data['ranking_correlation'].items()},
                'element_count': int(method_data['element_count'])
            }
        json.dump(serializable_results, f, indent=2)
    
    print("   ✓ Saved to ./demo_results/")
    
    print("\n" + "="*80)
    print("DEMO COMPLETE!")
    print("="*80)
    print("\nKey Findings:")
    print(f"• Statistical method F1: {results['methods']['Statistical (TF-IDF + Rules)']['overall_metrics']['f1']:.3f}")
    if transformer:
        print(f"• Transformer method F1: {results['methods']['Transformer (spaCy RoBERTa)']['overall_metrics']['f1']:.3f}")
    print("\nNext Steps:")
    print("1. Review visualizations in ./demo_results/figures/")
    print("2. Check detailed results in ./demo_results/analysis_results.json")
    print("3. Run full analysis on your data: python main_analysis.py your_data.csv")
    print("\n" + "="*80 + "\n")


def run_metrics_demo():
    """Demonstrate individual metric calculations"""
    
    print("\n" + "="*80)
    print("METRICS CALCULATION DEMO")
    print("="*80 + "\n")
    
    metrics_calc = MetricsCalculator()
    
    # Example data
    human_elements = ["gray sofa", "coffee table", "bookshelf", "window", "lamp"]
    model_elements = ["grey couch", "coffee table", "tall bookshelf", "window", "light"]
    
    print("Human elements:", human_elements)
    print("Model elements:", model_elements)
    print()
    
    # Calculate metrics
    print("1. Extraction Metrics (with semantic matching):")
    metrics = metrics_calc.calculate_extraction_metrics(
        human_elements, model_elements, use_semantic=True
    )
    print(f"   • Precision: {metrics['precision']:.3f}")
    print(f"   • Recall: {metrics['recall']:.3f}")
    print(f"   • F1-Score: {metrics['f1']:.3f}")
    print(f"   • Matched pairs: {len(metrics['matched_pairs'])}")
    for model, human in metrics['matched_pairs']:
        print(f"     - '{model}' ↔ '{human}'")
    
    # Ranking correlation
    print("\n2. Ranking Correlation:")
    human_rankings = [
        ("sofa", 5), ("table", 5), ("bookshelf", 4), ("window", 4), ("lamp", 3)
    ]
    model_rankings = [
        ("couch", 4.8), ("table", 4.5), ("bookshelf", 4.2), ("window", 3.9), ("light", 3.5)
    ]
    
    corr = metrics_calc.calculate_ranking_correlation(
        human_rankings, model_rankings, use_semantic=True
    )
    print(f"   • Spearman's ρ: {corr['spearman_rho']:.3f} (p={corr['spearman_pvalue']:.4f})")
    print(f"   • Kendall's τ: {corr['kendall_tau']:.3f} (p={corr['kendall_pvalue']:.4f})")
    
    if corr['spearman_pvalue'] < 0.05:
        print("   ✓ Correlation is statistically significant (p < 0.05)")
    else:
        print("   ⚠ Correlation is not significant")
    
    print("\n" + "="*80 + "\n")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--metrics":
        run_metrics_demo()
    else:
        run_demo()
