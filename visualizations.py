"""
Visualization Module for Fiction Element Analysis
Creates publication-quality figures for scientific papers
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Rectangle, FancyBboxPatch
from matplotlib import gridspec
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import Dict, List, Tuple
import json


class ResultVisualizer:
    """Creates scientific visualizations for analysis results"""
    
    def __init__(self, output_dir: str = "./visualizations"):
        """
        Args:
            output_dir: Directory to save visualization files
        """
        self.output_dir = output_dir
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        # Set publication-quality style
        sns.set_context("paper", font_scale=1.3)
        sns.set_style("whitegrid")
        
        # Color palette for methods
        self.method_colors = {
            'Statistical (TF-IDF + Rules)': '#2E86AB',
            'Transformer (spaCy RoBERTa)': '#A23B72',
            'LLM (Mistral-7B-Instruct)': '#F18F01',
            'Human': '#C73E1D'
        }
    
    def plot_precision_recall_f1_comparison(self, results: Dict, save_path: str = None):
        """
        Figure 1: Precision, Recall, F1 comparison across methods
        Bar chart with error bars (if multiple scenes)
        """
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        methods = []
        precision_scores = []
        recall_scores = []
        f1_scores = []
        
        for method_name, method_data in results['methods'].items():
            methods.append(self._format_method_name(method_name))
            overall = method_data['overall_metrics']
            precision_scores.append(overall['precision'])
            recall_scores.append(overall['recall'])
            f1_scores.append(overall['f1'])
        
        x = np.arange(len(methods))
        width = 0.6
        
        colors = [self.method_colors.get(m, '#333333') for m in methods]
        
        # Precision
        axes[0].bar(x, precision_scores, width, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
        axes[0].set_ylabel('Precision', fontsize=14, fontweight='bold')
        axes[0].set_title('(A) Precision', fontsize=15, fontweight='bold')
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(methods, rotation=45, ha='right')
        axes[0].set_ylim([0, 1.0])
        axes[0].axhline(y=0.5, color='red', linestyle='--', alpha=0.5, label='Baseline')
        axes[0].grid(axis='y', alpha=0.3)
        
        # Recall
        axes[1].bar(x, recall_scores, width, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
        axes[1].set_ylabel('Recall', fontsize=14, fontweight='bold')
        axes[1].set_title('(B) Recall', fontsize=15, fontweight='bold')
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(methods, rotation=45, ha='right')
        axes[1].set_ylim([0, 1.0])
        axes[1].axhline(y=0.5, color='red', linestyle='--', alpha=0.5)
        axes[1].grid(axis='y', alpha=0.3)
        
        # F1
        axes[2].bar(x, f1_scores, width, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
        axes[2].set_ylabel('F1-Score', fontsize=14, fontweight='bold')
        axes[2].set_title('(C) F1-Score', fontsize=15, fontweight='bold')
        axes[2].set_xticks(x)
        axes[2].set_xticklabels(methods, rotation=45, ha='right')
        axes[2].set_ylim([0, 1.0])
        axes[2].axhline(y=0.5, color='red', linestyle='--', alpha=0.5)
        axes[2].grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved precision-recall-F1 plot to {save_path}")
        
        plt.show()
        return fig
    
    def plot_category_performance_heatmap(self, results: Dict, save_path: str = None):
        """
        Figure 2: Heatmap of F1 scores by category and method
        Shows which methods perform best for different element types
        """
        # Extract category-level F1 scores
        methods = list(results['methods'].keys())
        categories = list(results['methods'][methods[0]]['category_metrics'].keys())
        
        # Shorten category names for display
        category_short = {
            'Key Objects / Landmarks': 'Objects',
            'Spatial Relationships & Layout': 'Spatial',
            'Scene Type & Context': 'Scene Type',
            'Lighting Conditions': 'Lighting',
            'Atmosphere / Weather / Emotional Tone': 'Atmosphere',
            'Descriptive Object Attributes (Color, Size, Texture)': 'Attributes',
            'Characters / Entities': 'Characters'
        }
        
        # Build F1 matrix
        f1_matrix = np.zeros((len(categories), len(methods)))
        
        for j, method in enumerate(methods):
            for i, category in enumerate(categories):
                if category in results['methods'][method]['category_metrics']:
                    f1_matrix[i, j] = results['methods'][method]['category_metrics'][category]['f1']
        
        # Create figure
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Plot heatmap
        im = ax.imshow(f1_matrix, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
        
        # Set ticks
        ax.set_xticks(np.arange(len(methods)))
        ax.set_yticks(np.arange(len(categories)))
        ax.set_xticklabels([self._format_method_name(m) for m in methods], rotation=45, ha='right')
        ax.set_yticklabels([category_short.get(c, c) for c in categories])
        
        # Add text annotations
        for i in range(len(categories)):
            for j in range(len(methods)):
                text = ax.text(j, i, f'{f1_matrix[i, j]:.2f}',
                             ha="center", va="center", color="black", fontsize=11, fontweight='bold')
        
        # Labels
        ax.set_xlabel('Extraction Method', fontsize=14, fontweight='bold')
        ax.set_ylabel('Element Category', fontsize=14, fontweight='bold')
        ax.set_title('F1-Score by Category and Method', fontsize=16, fontweight='bold', pad=20)
        
        # Colorbar
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('F1-Score', fontsize=12, fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved category heatmap to {save_path}")
        
        plt.show()
        return fig
    
    def plot_ranking_correlation(self, results: Dict, save_path: str = None):
        """
        Figure 3: Ranking correlation (Spearman's ρ) with statistical significance
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        methods = []
        rho_values = []
        p_values = []
        
        for method_name, method_data in results['methods'].items():
            methods.append(self._format_method_name(method_name))
            corr_data = method_data['ranking_correlation']
            rho_values.append(corr_data['spearman_rho'])
            p_values.append(corr_data['spearman_pvalue'])
        
        x = np.arange(len(methods))
        colors = [self.method_colors.get(m, '#333333') for m in methods]
        
        # Create bars
        bars = ax.bar(x, rho_values, width=0.6, color=colors, alpha=0.8, 
                     edgecolor='black', linewidth=1.5)
        
        # Add significance stars
        for i, (rho, p) in enumerate(zip(rho_values, p_values)):
            if p < 0.001:
                sig_text = '***'
            elif p < 0.01:
                sig_text = '**'
            elif p < 0.05:
                sig_text = '*'
            else:
                sig_text = 'ns'
            
            ax.text(i, rho + 0.05, sig_text, ha='center', va='bottom', 
                   fontsize=14, fontweight='bold')
        
        # Reference lines
        ax.axhline(y=0.5, color='red', linestyle='--', linewidth=2, alpha=0.7, 
                  label='Moderate correlation (ρ=0.5)')
        ax.axhline(y=0, color='gray', linestyle='-', linewidth=1, alpha=0.5)
        
        # Labels
        ax.set_ylabel("Spearman's ρ (Correlation)", fontsize=14, fontweight='bold')
        ax.set_xlabel('Extraction Method', fontsize=14, fontweight='bold')
        ax.set_title('Ranking Correlation with Human Judgments', fontsize=16, fontweight='bold', pad=15)
        ax.set_xticks(x)
        ax.set_xticklabels(methods, rotation=45, ha='right')
        ax.set_ylim([-0.2, 1.1])
        ax.grid(axis='y', alpha=0.3)
        ax.legend(loc='lower right', fontsize=11)
        
        # Add significance note
        ax.text(0.02, 0.98, '*** p<0.001, ** p<0.01, * p<0.05, ns=not significant', 
               transform=ax.transAxes, fontsize=9, va='top', 
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved ranking correlation plot to {save_path}")
        
        plt.show()
        return fig
    
    def plot_extraction_count_comparison(self, results: Dict, save_path: str = None):
        """
        Figure 4: Number of elements extracted by each method vs. humans
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Human count
        human_count = sum(len(v) for v in results['human_elements'].values())
        
        methods = ['Human'] + list(results['methods'].keys())
        counts = [human_count] + [results['methods'][m]['element_count'] for m in results['methods'].keys()]
        
        formatted_methods = ['Human'] + [self._format_method_name(m) for m in results['methods'].keys()]
        x = np.arange(len(methods))
        
        colors = [self.method_colors.get(m, '#C73E1D') for m in formatted_methods]
        
        bars = ax.bar(x, counts, width=0.6, color=colors, alpha=0.8, 
                     edgecolor='black', linewidth=1.5)
        
        # Add count labels on bars
        for i, (bar, count) in enumerate(zip(bars, counts)):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                   f'{int(count)}', ha='center', va='bottom', fontsize=12, fontweight='bold')
        
        ax.set_ylabel('Number of Elements Extracted', fontsize=14, fontweight='bold')
        ax.set_xlabel('Method', fontsize=14, fontweight='bold')
        ax.set_title('Element Extraction Count Comparison', fontsize=16, fontweight='bold', pad=15)
        ax.set_xticks(x)
        ax.set_xticklabels(formatted_methods, rotation=45, ha='right')
        ax.set_ylim([0, max(counts) * 1.15])
        ax.grid(axis='y', alpha=0.3)
        
        # Add reference line at human count
        ax.axhline(y=human_count, color='red', linestyle='--', linewidth=2, alpha=0.5, 
                  label=f'Human baseline (n={human_count})')
        ax.legend(loc='upper right', fontsize=11)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved extraction count plot to {save_path}")
        
        plt.show()
        return fig
    
    def plot_confusion_matrix(self, results: Dict, method_name: str, save_path: str = None):
        """
        Figure 5: Confusion matrix showing matched vs. unmatched elements
        """
        method_data = results['methods'][method_name]
        overall = method_data['overall_metrics']
        
        # Build confusion matrix
        tp = overall['true_positives']
        fp = overall['false_positives']
        fn = overall['false_negatives']
        tn = 0  # Not applicable for extraction
        
        cm = np.array([[tp, fn], [fp, tn]])
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        im = ax.imshow(cm, cmap='Blues', alpha=0.7)
        
        # Set ticks
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(['Extracted', 'Not Extracted'], fontsize=12)
        ax.set_yticklabels(['In Human\nAnnotation', 'Not in Human\nAnnotation'], fontsize=12)
        
        # Add text
        for i in range(2):
            for j in range(2):
                if i == 0 and j == 0:
                    label = f'True Positives\n{cm[i, j]}'
                elif i == 0 and j == 1:
                    label = f'False Negatives\n{cm[i, j]}'
                elif i == 1 and j == 0:
                    label = f'False Positives\n{cm[i, j]}'
                else:
                    label = 'N/A'
                
                ax.text(j, i, label, ha="center", va="center", 
                       color="black", fontsize=14, fontweight='bold')
        
        ax.set_xlabel('Model Prediction', fontsize=14, fontweight='bold')
        ax.set_ylabel('Human Ground Truth', fontsize=14, fontweight='bold')
        ax.set_title(f'Confusion Matrix: {self._format_method_name(method_name)}', 
                    fontsize=16, fontweight='bold', pad=20)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved confusion matrix to {save_path}")
        
        plt.show()
        return fig
    
    def plot_importance_distribution(self, results: Dict, save_path: str = None):
        """
        Figure 6: Distribution of importance scores (human vs. models)
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        axes = axes.flatten()
        
        # Human importance distribution
        human_importance = [score for _, score in results['human_rankings']]
        axes[0].hist(human_importance, bins=5, range=(1, 6), color='#C73E1D', 
                    alpha=0.7, edgecolor='black', linewidth=1.5)
        axes[0].set_xlabel('Importance Score', fontsize=12, fontweight='bold')
        axes[0].set_ylabel('Frequency', fontsize=12, fontweight='bold')
        axes[0].set_title('(A) Human Annotations', fontsize=14, fontweight='bold')
        axes[0].set_xticks([1, 2, 3, 4, 5])
        axes[0].grid(axis='y', alpha=0.3)
        
        # Model distributions
        for idx, (method_name, method_data) in enumerate(list(results['methods'].items())[:3], 1):
            model_importance = [score for _, score in method_data['rankings'][:len(human_importance)]]
            
            color = list(self.method_colors.values())[idx-1]
            axes[idx].hist(model_importance, bins=10, color=color, 
                         alpha=0.7, edgecolor='black', linewidth=1.5)
            axes[idx].set_xlabel('Importance/Confidence Score', fontsize=12, fontweight='bold')
            axes[idx].set_ylabel('Frequency', fontsize=12, fontweight='bold')
            axes[idx].set_title(f'({chr(65+idx)}) {self._format_method_name(method_name)}', 
                              fontsize=14, fontweight='bold')
            axes[idx].grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved importance distribution plot to {save_path}")
        
        plt.show()
        return fig
    
    def plot_scatter_importance_alignment(self, results: Dict, save_path: str = None):
        """
        Figure 7: Scatter plots showing importance alignment between human and models
        """
        n_methods = len(results['methods'])
        fig, axes = plt.subplots(1, n_methods, figsize=(5*n_methods, 5))
        
        if n_methods == 1:
            axes = [axes]
        
        human_dict = {name.lower(): score for name, score in results['human_rankings']}
        
        for idx, (method_name, method_data) in enumerate(results['methods'].items()):
            model_dict = {name.lower(): score for name, score in method_data['rankings']}
            
            # Find common elements
            aligned_human = []
            aligned_model = []
            
            for name in human_dict:
                if name in model_dict:
                    aligned_human.append(human_dict[name])
                    aligned_model.append(model_dict[name])
            
            if aligned_human:
                color = list(self.method_colors.values())[idx]
                axes[idx].scatter(aligned_human, aligned_model, alpha=0.6, s=100, 
                                color=color, edgecolors='black', linewidth=1)
                
                # Add diagonal line (perfect correlation)
                max_val = max(max(aligned_human), max(aligned_model))
                axes[idx].plot([0, max_val], [0, max_val], 'r--', linewidth=2, alpha=0.7, 
                             label='Perfect correlation')
                
                # Calculate and display correlation
                from scipy.stats import spearmanr
                rho, p = spearmanr(aligned_human, aligned_model)
                axes[idx].text(0.05, 0.95, f"ρ = {rho:.3f}\np = {p:.3f}", 
                             transform=axes[idx].transAxes, fontsize=11, 
                             verticalalignment='top',
                             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
            
            axes[idx].set_xlabel('Human Importance', fontsize=12, fontweight='bold')
            axes[idx].set_ylabel('Model Score', fontsize=12, fontweight='bold')
            axes[idx].set_title(f'{self._format_method_name(method_name)}', 
                              fontsize=13, fontweight='bold')
            axes[idx].grid(True, alpha=0.3)
            axes[idx].legend(loc='lower right', fontsize=9)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved scatter alignment plot to {save_path}")
        
        plt.show()
        return fig
    
    def create_interactive_dashboard(self, results: Dict, save_path: str = None):
        """
        Create interactive Plotly dashboard with all key metrics
        """
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Precision-Recall-F1 Comparison', 
                          'Ranking Correlation (Spearman ρ)',
                          'Element Count Comparison',
                          'Category Performance'),
            specs=[[{"type": "bar"}, {"type": "bar"}],
                   [{"type": "bar"}, {"type": "heatmap"}]]
        )
        
        methods = list(results['methods'].keys())
        formatted_methods = [self._format_method_name(m) for m in methods]
        
        # 1. PRF comparison
        for metric_name, metric_key in [('Precision', 'precision'), 
                                        ('Recall', 'recall'), 
                                        ('F1', 'f1')]:
            scores = [results['methods'][m]['overall_metrics'][metric_key] for m in methods]
            fig.add_trace(
                go.Bar(name=metric_name, x=formatted_methods, y=scores, 
                      text=[f'{s:.2f}' for s in scores], textposition='auto'),
                row=1, col=1
            )
        
        # 2. Ranking correlation
        rho_values = [results['methods'][m]['ranking_correlation']['spearman_rho'] 
                     for m in methods]
        fig.add_trace(
            go.Bar(x=formatted_methods, y=rho_values, 
                  text=[f'{r:.3f}' for r in rho_values], textposition='auto',
                  marker_color=['#2E86AB', '#A23B72', '#F18F01'][:len(methods)]),
            row=1, col=2
        )
        
        # 3. Element counts
        human_count = sum(len(v) for v in results['human_elements'].values())
        counts = [results['methods'][m]['element_count'] for m in methods]
        all_methods = ['Human'] + formatted_methods
        all_counts = [human_count] + counts
        
        fig.add_trace(
            go.Bar(x=all_methods, y=all_counts, 
                  text=[f'{c}' for c in all_counts], textposition='auto',
                  marker_color=['#C73E1D'] + ['#2E86AB', '#A23B72', '#F18F01'][:len(methods)]),
            row=2, col=1
        )
        
        # 4. Category heatmap
        categories = list(results['methods'][methods[0]]['category_metrics'].keys())
        category_short = {
            'Key Objects / Landmarks': 'Objects',
            'Spatial Relationships & Layout': 'Spatial',
            'Scene Type & Context': 'Scene Type',
            'Lighting Conditions': 'Lighting',
            'Atmosphere / Weather / Emotional Tone': 'Atmosphere',
            'Descriptive Object Attributes (Color, Size, Texture)': 'Attributes',
            'Characters / Entities': 'Characters'
        }
        
        f1_matrix = []
        for category in categories:
            row = [results['methods'][m]['category_metrics'].get(category, {}).get('f1', 0) 
                  for m in methods]
            f1_matrix.append(row)
        
        fig.add_trace(
            go.Heatmap(z=f1_matrix, 
                      x=formatted_methods,
                      y=[category_short.get(c, c) for c in categories],
                      colorscale='RdYlGn',
                      text=[[f'{v:.2f}' for v in row] for row in f1_matrix],
                      texttemplate='%{text}',
                      textfont={"size": 10},
                      colorbar=dict(title="F1")),
            row=2, col=2
        )
        
        # Update layout
        fig.update_layout(
            height=900,
            showlegend=True,
            title_text="Fiction Element Extraction: Comprehensive Analysis Dashboard",
            title_font_size=20
        )
        
        fig.update_xaxes(title_text="Method", row=1, col=1)
        fig.update_yaxes(title_text="Score", row=1, col=1)
        
        fig.update_xaxes(title_text="Method", row=1, col=2)
        fig.update_yaxes(title_text="Spearman's ρ", row=1, col=2)
        
        fig.update_xaxes(title_text="Method", row=2, col=1)
        fig.update_yaxes(title_text="Count", row=2, col=1)
        
        if save_path:
            fig.write_html(save_path)
            print(f"✓ Saved interactive dashboard to {save_path}")
        
        fig.show()
        return fig
    
    def generate_summary_table(self, results: Dict, save_path: str = None):
        """
        Generate summary statistics table for paper
        """
        rows = []
        
        for method_name, method_data in results['methods'].items():
            overall = method_data['overall_metrics']
            corr = method_data['ranking_correlation']
            
            row = {
                'Method': self._format_method_name(method_name),
                'Precision': f"{overall['precision']:.3f}",
                'Recall': f"{overall['recall']:.3f}",
                'F1-Score': f"{overall['f1']:.3f}",
                'Spearman ρ': f"{corr['spearman_rho']:.3f}",
                'p-value': f"{corr['spearman_pvalue']:.4f}",
                'Kendall τ': f"{corr['kendall_tau']:.3f}",
                'Elements': method_data['element_count']
            }
            rows.append(row)
        
        df = pd.DataFrame(rows)
        
        if save_path:
            df.to_csv(save_path, index=False)
            df.to_latex(save_path.replace('.csv', '.tex'), index=False)
            print(f"✓ Saved summary table to {save_path}")
        
        print("\n" + "="*80)
        print("SUMMARY STATISTICS TABLE")
        print("="*80)
        print(df.to_string(index=False))
        print("="*80 + "\n")
        
        return df
    
    def _format_method_name(self, name: str) -> str:
        """Shorten method names for display"""
        name_map = {
            'Statistical (TF-IDF + Rules)': 'Statistical',
            'Transformer (spaCy RoBERTa)': 'Transformer',
            'LLM (Mistral-7B-Instruct)': 'LLM'
        }
        return name_map.get(name, name)


# Export
__all__ = ['ResultVisualizer']
