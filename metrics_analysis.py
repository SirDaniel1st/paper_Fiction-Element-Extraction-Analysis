"""
Metrics and Evaluation Functions
Calculates Precision, Recall, F1, Spearman's ρ, Kendall's τ, and Fleiss' κ
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Set
from collections import defaultdict
from scipy.stats import spearmanr, kendalltau
from sklearn.metrics import precision_recall_fscore_support
from sentence_transformers import SentenceTransformer
import itertools


class MetricsCalculator:
    """
    Calculates evaluation metrics for extraction comparison
    Based on scientific metrics from recent NLP literature
    """
    
    def __init__(self, semantic_threshold: float = 0.85):
        """
        Args:
            semantic_threshold: Cosine similarity threshold for semantic equivalence
                               (Reimers & Gurevych, 2019)
        """
        self.semantic_threshold = semantic_threshold
        self.sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
    
    def calculate_extraction_metrics(self, 
                                     human_elements: List[str], 
                                     model_elements: List[str],
                                     use_semantic: bool = True) -> Dict[str, float]:
        """
        Calculate Precision, Recall, F1 for extracted elements
        
        Args:
            human_elements: List of element names extracted by humans
            model_elements: List of element names extracted by model
            use_semantic: Use semantic similarity for matching (True) or exact match (False)
        
        Returns:
            Dictionary with precision, recall, f1, and match details
        """
        if not human_elements or not model_elements:
            return {
                'precision': 0.0,
                'recall': 0.0,
                'f1': 0.0,
                'true_positives': 0,
                'false_positives': len(model_elements),
                'false_negatives': len(human_elements),
                'matched_pairs': []
            }
        
        if use_semantic:
            matches, tp, fp, fn = self._semantic_matching(human_elements, model_elements)
        else:
            matches, tp, fp, fn = self._exact_matching(human_elements, model_elements)
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        return {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'true_positives': tp,
            'false_positives': fp,
            'false_negatives': fn,
            'matched_pairs': matches,
            'total_human': len(human_elements),
            'total_model': len(model_elements)
        }
    
    def _exact_matching(self, 
                       human_elements: List[str], 
                       model_elements: List[str]) -> Tuple[List, int, int, int]:
        """Exact string matching (case-insensitive)"""
        human_set = set(e.lower().strip() for e in human_elements)
        model_set = set(e.lower().strip() for e in model_elements)
        
        matches = list(human_set & model_set)
        tp = len(matches)
        fp = len(model_set - human_set)
        fn = len(human_set - model_set)
        
        matched_pairs = [(m, m) for m in matches]
        
        return matched_pairs, tp, fp, fn
    
    def _semantic_matching(self, 
                          human_elements: List[str], 
                          model_elements: List[str]) -> Tuple[List, int, int, int]:
        """
        Semantic matching using sentence transformers
        Based on Reimers & Gurevych (2019) sentence-BERT
        """
        # Encode all elements
        human_embeddings = self.sentence_model.encode(human_elements)
        model_embeddings = self.sentence_model.encode(model_elements)
        
        # Calculate cosine similarities
        from sklearn.metrics.pairwise import cosine_similarity
        similarities = cosine_similarity(model_embeddings, human_embeddings)
        
        # Greedy matching: match each model element to best human element
        matched_pairs = []
        matched_human_indices = set()
        matched_model_indices = set()
        
        # Sort by similarity
        matches_list = []
        for i in range(len(model_elements)):
            for j in range(len(human_elements)):
                if similarities[i, j] >= self.semantic_threshold:
                    matches_list.append((similarities[i, j], i, j))
        
        matches_list.sort(reverse=True)
        
        # Greedy assignment
        for sim, model_idx, human_idx in matches_list:
            if model_idx not in matched_model_indices and human_idx not in matched_human_indices:
                matched_pairs.append((model_elements[model_idx], human_elements[human_idx]))
                matched_model_indices.add(model_idx)
                matched_human_indices.add(human_idx)
        
        tp = len(matched_pairs)
        fp = len(model_elements) - len(matched_model_indices)
        fn = len(human_elements) - len(matched_human_indices)
        
        return matched_pairs, tp, fp, fn
    
    def calculate_ranking_correlation(self,
                                     human_rankings: List[Tuple[str, float]],
                                     model_rankings: List[Tuple[str, float]],
                                     use_semantic: bool = True) -> Dict[str, float]:
        """
        Calculate Spearman's ρ and Kendall's τ for ranking correlation
        
        Args:
            human_rankings: List of (element_name, importance_score) from humans
            model_rankings: List of (element_name, score) from model
            use_semantic: Use semantic matching to align elements
        
        Returns:
            Dictionary with correlation coefficients and p-values
        """
        if not human_rankings or not model_rankings:
            return {
                'spearman_rho': 0.0,
                'spearman_pvalue': 1.0,
                'kendall_tau': 0.0,
                'kendall_pvalue': 1.0,
                'num_aligned': 0
            }
        
        # Align rankings (match elements)
        if use_semantic:
            aligned_scores = self._align_rankings_semantic(human_rankings, model_rankings)
        else:
            aligned_scores = self._align_rankings_exact(human_rankings, model_rankings)
        
        if len(aligned_scores) < 2:
            return {
                'spearman_rho': 0.0,
                'spearman_pvalue': 1.0,
                'kendall_tau': 0.0,
                'kendall_pvalue': 1.0,
                'num_aligned': len(aligned_scores)
            }
        
        human_scores = [h for h, m in aligned_scores]
        model_scores = [m for h, m in aligned_scores]
        
        # Calculate Spearman's ρ
        spearman_rho, spearman_p = spearmanr(human_scores, model_scores)
        
        # Calculate Kendall's τ
        kendall_tau, kendall_p = kendalltau(human_scores, model_scores)
        
        return {
            'spearman_rho': float(spearman_rho),
            'spearman_pvalue': float(spearman_p),
            'kendall_tau': float(kendall_tau),
            'kendall_pvalue': float(kendall_p),
            'num_aligned': len(aligned_scores),
            'alignment_rate': len(aligned_scores) / len(human_rankings)
        }
    
    def _align_rankings_exact(self,
                             human_rankings: List[Tuple[str, float]],
                             model_rankings: List[Tuple[str, float]]) -> List[Tuple[float, float]]:
        """Align rankings using exact string matching"""
        human_dict = {name.lower().strip(): score for name, score in human_rankings}
        model_dict = {name.lower().strip(): score for name, score in model_rankings}
        
        aligned = []
        for name in human_dict:
            if name in model_dict:
                aligned.append((human_dict[name], model_dict[name]))
        
        return aligned
    
    def _align_rankings_semantic(self,
                                human_rankings: List[Tuple[str, float]],
                                model_rankings: List[Tuple[str, float]]) -> List[Tuple[float, float]]:
        """Align rankings using semantic similarity"""
        if not human_rankings or not model_rankings:
            return []
        
        human_names = [name for name, score in human_rankings]
        model_names = [name for name, score in model_rankings]
        
        human_embeddings = self.sentence_model.encode(human_names)
        model_embeddings = self.sentence_model.encode(model_names)
        
        from sklearn.metrics.pairwise import cosine_similarity
        similarities = cosine_similarity(model_embeddings, human_embeddings)
        
        aligned = []
        matched_human = set()
        matched_model = set()
        
        # Greedy matching
        for i in range(len(model_names)):
            best_j = np.argmax(similarities[i])
            if similarities[i, best_j] >= self.semantic_threshold:
                if best_j not in matched_human and i not in matched_model:
                    human_score = human_rankings[best_j][1]
                    model_score = model_rankings[i][1]
                    aligned.append((human_score, model_score))
                    matched_human.add(best_j)
                    matched_model.add(i)
        
        return aligned
    
    @staticmethod
    def calculate_fleiss_kappa(ratings: np.ndarray) -> float:
        """
        Calculate Fleiss' Kappa for inter-rater reliability
        Based on Fleiss (1971), standard metric for multiple raters
        
        Args:
            ratings: n x k matrix where n=items, k=categories
                    Each cell contains count of raters assigning that category
        
        Returns:
            Fleiss' Kappa coefficient
        """
        n_items, n_categories = ratings.shape
        n_raters = ratings.sum(axis=1)[0]  # Assume same number of raters per item
        
        # Calculate P (proportion of agreement)
        P = np.sum(ratings * (ratings - 1), axis=1) / (n_raters * (n_raters - 1))
        P_bar = np.mean(P)
        
        # Calculate P_e (expected proportion by chance)
        p_j = np.sum(ratings, axis=0) / (n_items * n_raters)
        P_e = np.sum(p_j ** 2)
        
        # Calculate Kappa
        if P_e == 1:
            return 0.0
        
        kappa = (P_bar - P_e) / (1 - P_e)
        return float(kappa)
    
    @staticmethod
    def calculate_kendalls_w(rankings: np.ndarray) -> Tuple[float, float]:
        """
        Calculate Kendall's W (coefficient of concordance) for ranking agreement
        
        Args:
            rankings: m x n matrix where m=raters, n=items (each cell is a rank)
        
        Returns:
            (W, p-value)
        """
        m, n = rankings.shape  # m raters, n items
        
        # Sum of ranks for each item
        rank_sums = np.sum(rankings, axis=0)
        
        # Mean of rank sums
        mean_rank_sum = np.mean(rank_sums)
        
        # Sum of squared deviations
        S = np.sum((rank_sums - mean_rank_sum) ** 2)
        
        # Maximum possible S
        S_max = (m ** 2) * (n ** 3 - n) / 12
        
        # Kendall's W
        W = S / S_max if S_max > 0 else 0
        
        # Chi-square statistic
        chi_square = m * (n - 1) * W
        
        # P-value
        from scipy.stats import chi2
        p_value = 1 - chi2.cdf(chi_square, n - 1)
        
        return float(W), float(p_value)


class ElementComparator:
    """
    Compares human annotations with automated extraction methods
    """
    
    def __init__(self):
        self.metrics_calc = MetricsCalculator()
    
    def load_human_data(self, csv_path: str) -> pd.DataFrame:
        """Load human annotation data from CSV"""
        df = pd.read_csv(csv_path)
        
        # Parse JSON columns
        for col in ['ExtractionJSON', 'TopFiveJSON', 'ReflectionJSON']:
            if col in df.columns:
                df[col] = df[col].apply(lambda x: json.loads(x) if pd.notna(x) else {})
        
        return df
    
    def extract_human_elements(self, extraction_json: Dict) -> Dict[str, List[str]]:
        """Extract element names from human annotation JSON"""
        elements_by_category = {}
        
        for category, items in extraction_json.items():
            if isinstance(items, list):
                element_names = []
                for item in items:
                    if isinstance(item, dict):
                        name = item.get('name', item.get('description', ''))
                        if name and name != "None present":
                            element_names.append(str(name))
                    elif isinstance(item, str) and item != "None present":
                        element_names.append(item)
                
                elements_by_category[category] = element_names
        
        return elements_by_category
    
    def extract_human_rankings(self, extraction_json: Dict) -> List[Tuple[str, float]]:
        """Extract importance rankings from human annotations"""
        rankings = []
        
        for category, items in extraction_json.items():
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, dict):
                        name = item.get('name', item.get('description', ''))
                        importance = item.get('importance', 3)
                        if name and name != "None present":
                            rankings.append((str(name), float(importance)))
        
        return rankings
    
    def compare_methods(self,
                       scene_text: str,
                       human_data: Dict,
                       extractors: List) -> Dict:
        """
        Compare all extraction methods against human annotations
        
        Args:
            scene_text: The fiction passage text
            human_data: Human annotation data
            extractors: List of extractor objects (Statistical, Transformer, LLM)
        
        Returns:
            Dictionary with comparison results for each method
        """
        results = {
            'scene_text': scene_text,
            'human_elements': self.extract_human_elements(human_data),
            'human_rankings': self.extract_human_rankings(human_data),
            'methods': {}
        }
        
        # Get human element counts
        human_total = sum(len(v) for v in results['human_elements'].values())
        
        # Compare each automated method
        for extractor in extractors:
            print(f"\n  Analyzing {extractor.name}...")
            
            # Extract elements
            model_elements_dict = extractor.extract_elements(scene_text)
            model_rankings = extractor.rank_elements(model_elements_dict)
            
            # Flatten model elements
            model_elements = []
            for category, items in model_elements_dict.items():
                for item in items:
                    name = item.get('name', item.get('description', ''))
                    if name:
                        model_elements.append(str(name))
            
            # Calculate metrics by category
            category_metrics = {}
            for category in results['human_elements']:
                if category in model_elements_dict:
                    human_cat = results['human_elements'][category]
                    model_cat = [item.get('name', item.get('description', '')) 
                               for item in model_elements_dict[category] if item]
                    model_cat = [str(x) for x in model_cat if x]
                    
                    metrics = self.metrics_calc.calculate_extraction_metrics(
                        human_cat, model_cat, use_semantic=True
                    )
                    category_metrics[category] = metrics
            
            # Overall extraction metrics
            human_all = [e for elements in results['human_elements'].values() for e in elements]
            overall_metrics = self.metrics_calc.calculate_extraction_metrics(
                human_all, model_elements, use_semantic=True
            )
            
            # Ranking correlation
            ranking_corr = self.metrics_calc.calculate_ranking_correlation(
                results['human_rankings'], model_rankings, use_semantic=True
            )
            
            results['methods'][extractor.name] = {
                'extracted_elements': model_elements_dict,
                'rankings': model_rankings,
                'category_metrics': category_metrics,
                'overall_metrics': overall_metrics,
                'ranking_correlation': ranking_corr,
                'element_count': len(model_elements)
            }
        
        return results


def calculate_inter_rater_reliability(human_annotations: List[Dict]) -> Dict:
    """
    Calculate inter-rater reliability across multiple human annotators
    
    Args:
        human_annotations: List of annotation dictionaries from different raters
    
    Returns:
        Dictionary with Fleiss' Kappa and Kendall's W statistics
    """
    metrics_calc = MetricsCalculator()
    
    # Extract all unique elements across all raters
    all_elements = set()
    for annotation in human_annotations:
        for category, items in annotation.items():
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, dict):
                        name = item.get('name', item.get('description', ''))
                        if name and name != "None present":
                            all_elements.add(str(name))
    
    all_elements = sorted(list(all_elements))
    n_elements = len(all_elements)
    n_raters = len(human_annotations)
    
    # Create presence matrix for Fleiss' Kappa (element x present/absent)
    presence_matrix = np.zeros((n_elements, 2))  # 2 categories: present/absent
    
    for elem_idx, element in enumerate(all_elements):
        for annotation in human_annotations:
            found = False
            for category, items in annotation.items():
                if isinstance(items, list):
                    for item in items:
                        if isinstance(item, dict):
                            name = item.get('name', item.get('description', ''))
                            if str(name) == element:
                                found = True
                                break
                if found:
                    break
            
            if found:
                presence_matrix[elem_idx, 0] += 1  # Present
            else:
                presence_matrix[elem_idx, 1] += 1  # Absent
    
    # Calculate Fleiss' Kappa
    fleiss_kappa = metrics_calc.calculate_fleiss_kappa(presence_matrix)
    
    # Create rankings matrix for Kendall's W
    # Extract importance scores for common elements
    common_elements = [e for e in all_elements if sum(presence_matrix[all_elements.index(e), :]) >= n_raters * 0.5]
    
    if common_elements:
        rankings_matrix = np.zeros((n_raters, len(common_elements)))
        
        for rater_idx, annotation in enumerate(human_annotations):
            for elem_idx, element in enumerate(common_elements):
                importance = 0
                for category, items in annotation.items():
                    if isinstance(items, list):
                        for item in items:
                            if isinstance(item, dict):
                                name = item.get('name', item.get('description', ''))
                                if str(name) == element:
                                    importance = item.get('importance', 3)
                                    break
                
                rankings_matrix[rater_idx, elem_idx] = importance
        
        kendalls_w, kendalls_p = metrics_calc.calculate_kendalls_w(rankings_matrix)
    else:
        kendalls_w, kendalls_p = 0.0, 1.0
    
    return {
        'fleiss_kappa': fleiss_kappa,
        'kendalls_w': kendalls_w,
        'kendalls_p_value': kendalls_p,
        'n_raters': n_raters,
        'n_elements': n_elements,
        'n_common_elements': len(common_elements) if common_elements else 0
    }


# Export functions
__all__ = [
    'MetricsCalculator',
    'ElementComparator',
    'calculate_inter_rater_reliability'
]
