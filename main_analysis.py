"""
Main Execution Script
Runs complete analysis pipeline for fiction element extraction comparison
"""

import pandas as pd
import numpy as np
import json
import sys
import os
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Import our modules
from fiction_element_analysis import (
    StatisticalExtractor,
    TransformerExtractor,
    LLMExtractor
)
from metrics_analysis import (
    ElementComparator,
    calculate_inter_rater_reliability
)
from visualizations import ResultVisualizer


def load_scene_text(scene_name: str) -> str:
    """
    Load the actual fiction passage text
    You'll need to provide the actual text for each scene
    """
    # Example scenes - replace with your actual fiction passages
    scenes = {
        "Scene A - Indoor Living Room": """
The plush gray sofa stretched against the far wall, a low wooden coffee table 
positioned before it with an open book and a half-finished cup of herbal tea 
beside a small vase of yellow daisies. A tall bookshelf reached almost to the 
ceiling, its shelves stacked with framed photographs and dusty souvenirs from 
forgotten trips. The large window to the left was floor to ceiling, revealing 
distant neighboring buildings whose façades glowed with pale orange streetlights, 
a dim halo barely competing with the soft interior glow of a single lamp casting 
a gentle warmth across the woven rug and muted teal walls. Above the sofa hung 
an abstract painting—swirls of blues and greens—that lent the space a contemporary 
yet inviting feel, as if the room itself held its breath in quiet comfort. Evening 
twilight pressed against the glass, creating an atmosphere of solitude and reflection.
""",
        # Add more scenes here
    }
    
    return scenes.get(scene_name, "")


def run_complete_analysis(csv_path: str, 
                          output_dir: str = "./results",
                          use_llm: bool = True,
                          llm_api_url: str = "http://localhost:11434/api/generate"):
    """
    Run the complete analysis pipeline
    
    Args:
        csv_path: Path to human annotation CSV file
        output_dir: Directory to save results
        use_llm: Whether to use LLM extraction (requires Ollama running)
        llm_api_url: URL for LLM API
    """
    
    print("\n" + "="*80)
    print("FICTION ELEMENT EXTRACTION ANALYSIS")
    print("Comparing Human Annotations with Automated Methods")
    print("="*80 + "\n")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(f"{output_dir}/figures", exist_ok=True)
    
    # Initialize extractors
    print("1. Initializing extraction methods...")
    print("   ├─ Statistical (TF-IDF + Rules)")
    statistical_extractor = StatisticalExtractor()
    
    print("   ├─ Transformer (spaCy RoBERTa)")
    try:
        transformer_extractor = TransformerExtractor()
        print("   │  ✓ spaCy transformer model loaded")
    except Exception as e:
        print(f"   │  ✗ Error loading transformer: {e}")
        transformer_extractor = None
    
    if use_llm:
        print("   └─ LLM (Mistral-7B-Instruct)")
        try:
            llm_extractor = LLMExtractor(api_url=llm_api_url)
            print("      ✓ LLM extractor initialized")
        except Exception as e:
            print(f"      ✗ Error initializing LLM: {e}")
            llm_extractor = None
    else:
        print("   └─ LLM extraction disabled")
        llm_extractor = None
    
    # Collect active extractors
    extractors = [statistical_extractor]
    if transformer_extractor:
        extractors.append(transformer_extractor)
    if llm_extractor:
        extractors.append(llm_extractor)
    
    print(f"\n   Active methods: {len(extractors)}")
    
    # Load human data
    print("\n2. Loading human annotation data...")
    try:
        comparator = ElementComparator()
        human_df = comparator.load_human_data(csv_path)
        print(f"   ✓ Loaded {len(human_df)} annotations")
        print(f"   ✓ Columns: {', '.join(human_df.columns.tolist())}")
    except Exception as e:
        print(f"   ✗ Error loading data: {e}")
        return None
    
    # Process each scene
    print("\n3. Processing scenes and comparing methods...")
    all_results = []
    
    for idx, row in human_df.iterrows():
        scene_name = row.get('SceneName', f'Scene {idx+1}')
        print(f"\n   Scene: {scene_name}")
        print(f"   {'─' * 70}")
        
        # Get scene text
        scene_text = load_scene_text(scene_name)
        if not scene_text:
            print(f"   ⚠ No text found for {scene_name}, skipping...")
            continue
        
        # Get human annotation
        human_annotation = row.get('ExtractionJSON', {})
        if isinstance(human_annotation, str):
            human_annotation = json.loads(human_annotation)
        
        # Compare methods
        try:
            results = comparator.compare_methods(
                scene_text=scene_text,
                human_data=human_annotation,
                extractors=extractors
            )
            all_results.append(results)
            
            # Print quick summary
            print(f"\n   Summary for {scene_name}:")
            for method_name, method_data in results['methods'].items():
                overall = method_data['overall_metrics']
                corr = method_data['ranking_correlation']
                print(f"   • {method_name}:")
                print(f"     - F1: {overall['f1']:.3f} | Precision: {overall['precision']:.3f} | Recall: {overall['recall']:.3f}")
                print(f"     - Spearman ρ: {corr['spearman_rho']:.3f} (p={corr['spearman_pvalue']:.4f})")
            
        except Exception as e:
            print(f"   ✗ Error processing scene: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    if not all_results:
        print("\n✗ No results generated. Check scene text and annotations.")
        return None
    
    print(f"\n   ✓ Processed {len(all_results)} scenes successfully")
    
    # Aggregate results across all scenes
    print("\n4. Aggregating results across scenes...")
    aggregated_results = aggregate_scene_results(all_results)
    
    # Calculate inter-rater reliability if multiple annotators
    print("\n5. Calculating inter-rater reliability...")
    human_annotations = [row['ExtractionJSON'] for _, row in human_df.iterrows()]
    reliability = calculate_inter_rater_reliability(human_annotations)
    
    print(f"   • Fleiss' Kappa: {reliability['fleiss_kappa']:.3f}")
    print(f"   • Kendall's W: {reliability['kendalls_w']:.3f} (p={reliability['kendalls_p_value']:.4f})")
    print(f"   • Number of raters: {reliability['n_raters']}")
    
    # Generate visualizations
    print("\n6. Generating visualizations...")
    visualizer = ResultVisualizer(output_dir=f"{output_dir}/figures")
    
    # Use first scene for detailed visualizations
    sample_result = all_results[0]
    
    print("   ├─ Precision-Recall-F1 comparison...")
    visualizer.plot_precision_recall_f1_comparison(
        aggregated_results,
        save_path=f"{output_dir}/figures/fig1_precision_recall_f1.png"
    )
    
    print("   ├─ Category performance heatmap...")
    visualizer.plot_category_performance_heatmap(
        sample_result,
        save_path=f"{output_dir}/figures/fig2_category_heatmap.png"
    )
    
    print("   ├─ Ranking correlation...")
    visualizer.plot_ranking_correlation(
        aggregated_results,
        save_path=f"{output_dir}/figures/fig3_ranking_correlation.png"
    )
    
    print("   ├─ Element count comparison...")
    visualizer.plot_extraction_count_comparison(
        sample_result,
        save_path=f"{output_dir}/figures/fig4_element_counts.png"
    )
    
    print("   ├─ Importance distribution...")
    visualizer.plot_importance_distribution(
        sample_result,
        save_path=f"{output_dir}/figures/fig5_importance_dist.png"
    )
    
    print("   ├─ Scatter importance alignment...")
    visualizer.plot_scatter_importance_alignment(
        sample_result,
        save_path=f"{output_dir}/figures/fig6_scatter_alignment.png"
    )
    
    # Confusion matrices for each method
    for method_name in sample_result['methods'].keys():
        safe_name = method_name.replace(' ', '_').replace('(', '').replace(')', '')
        print(f"   ├─ Confusion matrix: {method_name}...")
        visualizer.plot_confusion_matrix(
            sample_result,
            method_name,
            save_path=f"{output_dir}/figures/fig7_confusion_{safe_name}.png"
        )
    
    print("   └─ Interactive dashboard...")
    visualizer.create_interactive_dashboard(
        aggregated_results,
        save_path=f"{output_dir}/figures/interactive_dashboard.html"
    )
    
    # Generate summary table
    print("\n7. Generating summary statistics table...")
    summary_df = visualizer.generate_summary_table(
        aggregated_results,
        save_path=f"{output_dir}/summary_statistics.csv"
    )
    
    # Save detailed results
    print("\n8. Saving detailed results...")
    
    # Convert results to JSON-serializable format
    results_to_save = {
        'metadata': {
            'n_scenes': len(all_results),
            'n_methods': len(extractors),
            'methods': [e.name for e in extractors],
            'inter_rater_reliability': reliability
        },
        'aggregated_results': convert_to_serializable(aggregated_results),
        'scene_results': [convert_to_serializable(r) for r in all_results]
    }
    
    with open(f"{output_dir}/detailed_results.json", 'w') as f:
        json.dump(results_to_save, f, indent=2)
    
    print(f"   ✓ Saved to {output_dir}/detailed_results.json")
    
    # Generate LaTeX table
    generate_latex_table(summary_df, reliability, f"{output_dir}/results_table.tex")
    
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE!")
    print("="*80)
    print(f"\nResults saved to: {output_dir}/")
    print(f"Figures saved to: {output_dir}/figures/")
    print("\nKey findings:")
    
    for method_name, method_data in aggregated_results['methods'].items():
        overall = method_data['overall_metrics']
        corr = method_data['ranking_correlation']
        print(f"\n{method_name}:")
        print(f"  • F1-Score: {overall['f1']:.3f}")
        print(f"  • Ranking correlation (ρ): {corr['spearman_rho']:.3f}")
        
        if corr['spearman_rho'] >= 0.5:
            print(f"  ✓ Moderate-to-high correlation with human judgments")
        else:
            print(f"  ⚠ Below moderate correlation threshold")
    
    print("\n" + "="*80 + "\n")
    
    return results_to_save


def aggregate_scene_results(all_results: list) -> dict:
    """Aggregate metrics across multiple scenes"""
    if len(all_results) == 1:
        return all_results[0]
    
    # Initialize aggregated structure
    aggregated = {
        'scene_text': "Multiple scenes",
        'human_elements': {},
        'human_rankings': [],
        'methods': {}
    }
    
    # Get method names
    method_names = list(all_results[0]['methods'].keys())
    
    for method_name in method_names:
        # Collect metrics across scenes
        precisions = []
        recalls = []
        f1s = []
        rhos = []
        
        for result in all_results:
            if method_name in result['methods']:
                overall = result['methods'][method_name]['overall_metrics']
                corr = result['methods'][method_name]['ranking_correlation']
                
                precisions.append(overall['precision'])
                recalls.append(overall['recall'])
                f1s.append(overall['f1'])
                rhos.append(corr['spearman_rho'])
        
        # Calculate means
        aggregated['methods'][method_name] = {
            'overall_metrics': {
                'precision': np.mean(precisions),
                'recall': np.mean(recalls),
                'f1': np.mean(f1s),
                'true_positives': 0,
                'false_positives': 0,
                'false_negatives': 0,
            },
            'ranking_correlation': {
                'spearman_rho': np.mean(rhos),
                'spearman_pvalue': np.mean([r['methods'][method_name]['ranking_correlation']['spearman_pvalue'] 
                                           for r in all_results if method_name in r['methods']]),
                'kendall_tau': 0,
                'kendall_pvalue': 1.0,
            },
            'element_count': int(np.mean([r['methods'][method_name]['element_count'] 
                                         for r in all_results if method_name in r['methods']])),
            'category_metrics': {}
        }
    
    return aggregated


def convert_to_serializable(obj):
    """Convert numpy types to Python native types for JSON serialization"""
    if isinstance(obj, dict):
        return {k: convert_to_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_serializable(item) for item in obj]
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    else:
        return obj


def generate_latex_table(summary_df: pd.DataFrame, reliability: dict, save_path: str):
    """Generate LaTeX table for paper"""
    latex = r"""
\begin{table}[htbp]
\centering
\caption{Comparison of Automated Fiction Element Extraction Methods Against Human Annotations}
\label{tab:results}
\begin{tabular}{lcccccc}
\toprule
\textbf{Method} & \textbf{Precision} & \textbf{Recall} & \textbf{F1} & \textbf{Spearman $\rho$} & \textbf{$p$-value} & \textbf{Elements} \\
\midrule
"""
    
    for _, row in summary_df.iterrows():
        latex += f"{row['Method']} & {row['Precision']} & {row['Recall']} & {row['F1-Score']} & {row['Spearman ρ']} & {row['p-value']} & {row['Elements']} \\\\\n"
    
    latex += r"""\midrule
\multicolumn{7}{l}{\textit{Human Inter-Rater Reliability:}} \\
"""
    latex += f"\\multicolumn{{7}}{{l}}{{Fleiss' $\\kappa$ = {reliability['fleiss_kappa']:.3f}, Kendall's $W$ = {reliability['kendalls_w']:.3f} ($p$ = {reliability['kendalls_p_value']:.4f})}} \\\\\n"
    
    latex += r"""\bottomrule
\end{tabular}
\begin{tablenotes}
\small
\item Note: All metrics calculated using semantic similarity matching (threshold=0.85).
\item Statistical significance: $p < 0.05$. $\rho$ values $> 0.5$ indicate moderate-to-high correlation.
\end{tablenotes}
\end{table}
"""
    
    with open(save_path, 'w') as f:
        f.write(latex)
    
    print(f"   ✓ Saved LaTeX table to {save_path}")


def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Analyze fiction element extraction: Compare human annotations with automated methods"
    )
    parser.add_argument(
        'csv_path',
        type=str,
        help='Path to CSV file with human annotations'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='./results',
        help='Directory to save results (default: ./results)'
    )
    parser.add_argument(
        '--no-llm',
        action='store_true',
        help='Disable LLM extraction (faster, but less comprehensive)'
    )
    parser.add_argument(
        '--llm-api',
        type=str,
        default='http://localhost:11434/api/generate',
        help='URL for LLM API (default: Ollama at localhost:11434)'
    )
    
    args = parser.parse_args()
    
    # Check if CSV exists
    if not os.path.exists(args.csv_path):
        print(f"Error: CSV file not found: {args.csv_path}")
        sys.exit(1)
    
    # Run analysis
    results = run_complete_analysis(
        csv_path=args.csv_path,
        output_dir=args.output_dir,
        use_llm=not args.no_llm,
        llm_api_url=args.llm_api
    )
    
    if results is None:
        print("Analysis failed. Check errors above.")
        sys.exit(1)
    
    print("✓ Analysis completed successfully!")
    sys.exit(0)


if __name__ == "__main__":
    main()
