"""
Fiction Element Extraction Analysis: Human vs. Automated Methods
Compares human annotations with Statistical, Transformer (spaCy), and LLM (Mistral-7B) approaches
"""

import pandas as pd
import numpy as np
import json
import re
from typing import Dict, List, Tuple, Any
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

# Statistical and ML libraries
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import precision_recall_fscore_support, cohen_kappa_score
from scipy.stats import spearmanr, kendalltau
import nltk
from nltk.corpus import wordnet
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk import pos_tag

# Transformer-based NLP
import spacy
from sentence_transformers import SentenceTransformer

# LLM integration
import requests
import time

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Rectangle
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)
    nltk.download('averaged_perceptron_tagger', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('omw-1.4', quiet=True)

# Set style for visualizations
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10


class FictionElementExtractor:
    """Base class for all extraction methods"""
    
    def __init__(self):
        self.name = "Base Extractor"
    
    def extract_elements(self, text: str) -> Dict[str, List[Dict]]:
        """Extract fiction elements from text"""
        raise NotImplementedError
    
    def rank_elements(self, elements: Dict[str, List[Dict]]) -> List[Tuple[str, float]]:
        """Rank extracted elements by importance"""
        raise NotImplementedError


class StatisticalExtractor(FictionElementExtractor):
    """
    Statistical baseline using TF-IDF, POS tagging, and rule-based patterns
    Based on Qaiser & Ali (2018) TF-IDF methodology
    """
    
    def __init__(self):
        super().__init__()
        self.name = "Statistical (TF-IDF + Rules)"
        self.vectorizer = TfidfVectorizer(
            max_features=50,
            stop_words='english',
            ngram_range=(1, 3)
        )
        
        # Rule-based patterns for different element types
        self.entity_patterns = [
            r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b',  # Proper nouns
            r'\b(?:sofa|chair|table|bed|desk|bookshelf|lamp|window|door|wall)\b',  # Furniture
            r'\b(?:room|kitchen|bedroom|hall|street|building|house)\b',  # Locations
        ]
        
        self.lighting_patterns = [
            r'\b(?:light|lamp|glow|shadow|dim|bright|dark|illuminat|shine)\w*\b',
            r'\b(?:twilight|dawn|dusk|noon|evening|morning|night)\b',
        ]
        
        self.atmosphere_patterns = [
            r'\b(?:quiet|peaceful|tense|eerie|warm|cold|comfort|cozy)\w*\b',
            r'\b(?:atmosphere|mood|feeling|sense|air)\b',
        ]
        
        self.color_patterns = [
            r'\b(?:red|blue|green|yellow|orange|purple|gray|grey|black|white|teal|brown)\b',
        ]
    
    def extract_elements(self, text: str) -> Dict[str, List[Dict]]:
        """Extract elements using statistical and rule-based methods"""
        elements = {
            "Key Objects / Landmarks": [],
            "Spatial Relationships & Layout": [],
            "Scene Type & Context": [],
            "Lighting Conditions": [],
            "Atmosphere / Weather / Emotional Tone": [],
            "Descriptive Object Attributes (Color, Size, Texture)": [],
            "Characters / Entities": []
        }
        
        # Tokenize and POS tag
        tokens = word_tokenize(text.lower())
        sentences = sent_tokenize(text)
        pos_tags = pos_tag(tokens)
        
        # TF-IDF analysis
        try:
            tfidf_matrix = self.vectorizer.fit_transform([text])
            feature_names = self.vectorizer.get_feature_names_out()
            tfidf_scores = dict(zip(feature_names, tfidf_matrix.toarray()[0]))
        except:
            tfidf_scores = {}
        
        # Extract nouns and noun phrases (Key Objects)
        noun_phrases = []
        for i, (word, tag) in enumerate(pos_tags):
            if tag.startswith('NN'):
                # Look for adjective + noun patterns
                phrase = word
                if i > 0 and pos_tags[i-1][1].startswith('JJ'):
                    phrase = pos_tags[i-1][0] + ' ' + word
                
                score = tfidf_scores.get(phrase, tfidf_scores.get(word, 0.1))
                if score > 0:
                    noun_phrases.append((phrase, score))
        
        # Add top noun phrases as key objects
        noun_phrases.sort(key=lambda x: x[1], reverse=True)
        for phrase, score in noun_phrases[:10]:
            elements["Key Objects / Landmarks"].append({
                "name": phrase.title(),
                "importance": min(5, int(score * 10) + 1),
                "confidence": float(score)
            })
        
        # Extract lighting elements
        for pattern in self.lighting_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                word = match.group()
                score = tfidf_scores.get(word.lower(), 0.3)
                elements["Lighting Conditions"].append({
                    "name": word.title(),
                    "importance": min(5, int(score * 8) + 2),
                    "confidence": float(score)
                })
        
        # Extract atmosphere descriptors
        for pattern in self.atmosphere_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                word = match.group()
                score = tfidf_scores.get(word.lower(), 0.3)
                elements["Atmosphere / Weather / Emotional Tone"].append({
                    "description": word.title(),
                    "importance": min(5, int(score * 8) + 2),
                    "confidence": float(score)
                })
        
        # Extract colors and descriptive attributes
        for pattern in self.color_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                word = match.group()
                elements["Descriptive Object Attributes (Color, Size, Texture)"].append({
                    "name": word.title(),
                    "importance": 3,
                    "confidence": 0.5
                })
        
        # Identify spatial relationships from prepositions
        spatial_preps = ['in', 'on', 'above', 'below', 'beside', 'near', 'against', 'across']
        for i, (word, tag) in enumerate(pos_tags):
            if word in spatial_preps and i > 0 and i < len(pos_tags) - 1:
                if pos_tags[i-1][1].startswith('NN') and pos_tags[i+1][1].startswith('NN'):
                    relation = f"{pos_tags[i-1][0]} {word} {pos_tags[i+1][0]}"
                    elements["Spatial Relationships & Layout"].append({
                        "description": relation.title(),
                        "importance": 4,
                        "confidence": 0.6
                    })
        
        # Scene type detection
        scene_indicators = {
            'indoor': ['room', 'wall', 'ceiling', 'floor', 'furniture', 'lamp'],
            'outdoor': ['street', 'sky', 'tree', 'building', 'road', 'park'],
            'living room': ['sofa', 'coffee table', 'bookshelf', 'tv'],
            'kitchen': ['stove', 'refrigerator', 'counter', 'sink'],
        }
        
        for scene_type, indicators in scene_indicators.items():
            if any(indicator in text.lower() for indicator in indicators):
                elements["Scene Type & Context"].append({
                    "description": scene_type.title(),
                    "importance": 5,
                    "confidence": 0.8
                })
        
        return elements
    
    def rank_elements(self, elements: Dict[str, List[Dict]]) -> List[Tuple[str, float]]:
        """Rank elements by TF-IDF score and rule-based importance"""
        ranked = []
        for category, items in elements.items():
            for item in items:
                name = item.get('name', item.get('description', 'Unknown'))
                importance = item.get('importance', 1)
                confidence = item.get('confidence', 0.5)
                
                # Combined score
                score = (importance * 0.6) + (confidence * 10 * 0.4)
                ranked.append((name, score))
        
        ranked.sort(key=lambda x: x[1], reverse=True)
        return ranked


class TransformerExtractor(FictionElementExtractor):
    """
    Transformer-based extraction using spaCy v3 with RoBERTa
    Based on Liu et al. (2019) RoBERTa and Honnibal et al. (2020) spaCy
    """
    
    def __init__(self):
        super().__init__()
        self.name = "Transformer (spaCy RoBERTa)"
        
        # Load spaCy transformer model
        try:
            self.nlp = spacy.load("en_core_web_trf")
            print("✓ Loaded spaCy transformer model (en_core_web_trf)")
        except:
            print("⚠ Transformer model not found. Installing...")
            import subprocess
            subprocess.run(["python", "-m", "spacy", "download", "en_core_web_trf"], 
                         capture_output=True)
            self.nlp = spacy.load("en_core_web_trf")
        
        # Load sentence transformer for semantic similarity
        self.sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Entity type mapping to our categories
        self.entity_category_map = {
            'PERSON': 'Characters / Entities',
            'ORG': 'Key Objects / Landmarks',
            'GPE': 'Key Objects / Landmarks',
            'LOC': 'Key Objects / Landmarks',
            'PRODUCT': 'Key Objects / Landmarks',
            'EVENT': 'Scene Type & Context',
            'TIME': 'Lighting Conditions',
            'DATE': 'Scene Type & Context',
        }
    
    def extract_elements(self, text: str) -> Dict[str, List[Dict]]:
        """Extract elements using transformer-based NER and dependency parsing"""
        elements = {
            "Key Objects / Landmarks": [],
            "Spatial Relationships & Layout": [],
            "Scene Type & Context": [],
            "Lighting Conditions": [],
            "Atmosphere / Weather / Emotional Tone": [],
            "Descriptive Object Attributes (Color, Size, Texture)": [],
            "Characters / Entities": []
        }
        
        doc = self.nlp(text)
        
        # Named Entity Recognition
        for ent in doc.ents:
            category = self.entity_category_map.get(ent.label_, 'Key Objects / Landmarks')
            
            # Calculate importance based on frequency and position
            importance = self._calculate_importance(ent, doc)
            
            elements[category].append({
                "name": ent.text,
                "type": ent.label_,
                "importance": importance,
                "confidence": float(ent._.get('confidence', 0.8) if hasattr(ent._, 'confidence') else 0.8)
            })
        
        # Extract noun chunks (objects)
        for chunk in doc.noun_chunks:
            # Filter out very common words
            if len(chunk.text.split()) >= 2 or chunk.root.pos_ in ['NOUN', 'PROPN']:
                importance = self._calculate_chunk_importance(chunk, doc)
                
                elements["Key Objects / Landmarks"].append({
                    "name": chunk.text,
                    "importance": importance,
                    "confidence": 0.7
                })
        
        # Dependency parsing for spatial relationships
        spatial_deps = ['prep', 'pobj', 'advmod', 'acomp']
        spatial_preps = {'in', 'on', 'at', 'above', 'below', 'beside', 'near', 'under', 'over'}
        
        for token in doc:
            if token.text.lower() in spatial_preps:
                # Find related entities
                subject = None
                object_rel = None
                
                for child in token.children:
                    if child.dep_ == 'pobj':
                        object_rel = child.text
                
                if token.head.pos_ in ['NOUN', 'PROPN']:
                    subject = token.head.text
                
                if subject and object_rel:
                    elements["Spatial Relationships & Layout"].append({
                        "description": f"{subject} {token.text} {object_rel}",
                        "importance": 4,
                        "confidence": 0.75
                    })
        
        # Extract adjectives for descriptive attributes
        colors = {'red', 'blue', 'green', 'yellow', 'orange', 'purple', 'gray', 'grey', 
                 'black', 'white', 'teal', 'brown', 'pink'}
        sizes = {'large', 'small', 'big', 'tiny', 'huge', 'tall', 'short', 'wide', 'narrow'}
        textures = {'soft', 'hard', 'smooth', 'rough', 'plush', 'wooden', 'metal', 'fabric'}
        
        for token in doc:
            if token.pos_ == 'ADJ':
                if token.text.lower() in colors:
                    elements["Descriptive Object Attributes (Color, Size, Texture)"].append({
                        "name": token.text,
                        "attribute_type": "color",
                        "importance": 3,
                        "confidence": 0.9
                    })
                elif token.text.lower() in sizes:
                    elements["Descriptive Object Attributes (Color, Size, Texture)"].append({
                        "name": token.text,
                        "attribute_type": "size",
                        "importance": 3,
                        "confidence": 0.85
                    })
                elif token.text.lower() in textures:
                    elements["Descriptive Object Attributes (Color, Size, Texture)"].append({
                        "name": token.text,
                        "attribute_type": "texture",
                        "importance": 3,
                        "confidence": 0.8
                    })
        
        # Lighting and atmosphere detection
        lighting_words = {'light', 'lamp', 'glow', 'shadow', 'bright', 'dim', 'dark', 
                         'twilight', 'dawn', 'dusk', 'illuminat'}
        atmosphere_words = {'quiet', 'peaceful', 'tense', 'eerie', 'warm', 'cold', 
                           'comfort', 'cozy', 'inviting', 'somber'}
        
        for token in doc:
            lemma = token.lemma_.lower()
            if any(lw in lemma for lw in lighting_words):
                elements["Lighting Conditions"].append({
                    "name": token.text,
                    "importance": 4,
                    "confidence": 0.7
                })
            
            if lemma in atmosphere_words or token.pos_ == 'ADJ':
                # Check if it's describing atmosphere
                if token.dep_ in ['amod', 'acomp', 'advmod']:
                    elements["Atmosphere / Weather / Emotional Tone"].append({
                        "description": token.text,
                        "importance": 3,
                        "confidence": 0.65
                    })
        
        return elements
    
    def _calculate_importance(self, ent, doc):
        """Calculate entity importance based on position and frequency"""
        # Position weight (earlier = more important)
        position_score = 1 - (ent.start / len(doc))
        
        # Frequency
        frequency = sum(1 for token in doc if token.text.lower() == ent.text.lower())
        freq_score = min(frequency / 3, 1.0)
        
        # Combined score (1-5 scale)
        importance = int(1 + (position_score * 0.6 + freq_score * 0.4) * 4)
        return min(5, max(1, importance))
    
    def _calculate_chunk_importance(self, chunk, doc):
        """Calculate noun chunk importance"""
        # Check if it's a proper noun or important object
        if chunk.root.pos_ == 'PROPN':
            return 5
        
        # Position in document
        position_score = 1 - (chunk.start / len(doc))
        
        # Dependency role
        dep_importance = {'nsubj': 5, 'dobj': 4, 'pobj': 3, 'attr': 4}
        dep_score = dep_importance.get(chunk.root.dep_, 3) / 5
        
        importance = int(1 + (position_score * 0.4 + dep_score * 0.6) * 4)
        return min(5, max(1, importance))
    
    def rank_elements(self, elements: Dict[str, List[Dict]]) -> List[Tuple[str, float]]:
        """Rank elements by importance and confidence scores"""
        ranked = []
        for category, items in elements.items():
            for item in items:
                name = item.get('name', item.get('description', 'Unknown'))
                importance = item.get('importance', 1)
                confidence = item.get('confidence', 0.5)
                
                # Weighted score
                score = (importance * 0.7) + (confidence * 5 * 0.3)
                ranked.append((name, score))
        
        ranked.sort(key=lambda x: x[1], reverse=True)
        return ranked


class LLMExtractor(FictionElementExtractor):
    """
    LLM-based extraction using Mistral-7B-Instruct
    Based on Jiang et al. (2023) Mistral 7B
    """
    
    def __init__(self, api_url: str = "http://localhost:11434/api/generate", 
                 model: str = "mistral:7b-instruct"):
        super().__init__()
        self.name = "LLM (Mistral-7B-Instruct)"
        self.api_url = api_url
        self.model = model
        self.timeout = 60
        
        # Few-shot examples for better extraction
        self.few_shot_examples = """
Example 1:
Text: "The old wooden table sat in the corner, illuminated by a single flickering candle."
Output: {
  "Key Objects / Landmarks": [
    {"name": "wooden table", "importance": 5, "reason": "primary object"},
    {"name": "candle", "importance": 4, "reason": "light source"}
  ],
  "Lighting Conditions": [
    {"name": "flickering candle", "importance": 5, "reason": "only light source"}
  ],
  "Descriptive Object Attributes (Color, Size, Texture)": [
    {"name": "old", "importance": 3},
    {"name": "wooden", "importance": 3}
  ],
  "Spatial Relationships & Layout": [
    {"description": "table in corner", "importance": 4}
  ]
}
"""
    
    def extract_elements(self, text: str) -> Dict[str, List[Dict]]:
        """Extract elements using Mistral-7B with structured prompting"""
        
        prompt = f"""You are an expert at analyzing fiction and extracting story elements.

Extract the following elements from the text and rate their importance (1-5):

Categories:
1. Key Objects / Landmarks: Main physical objects (furniture, items)
2. Spatial Relationships & Layout: How objects relate spatially
3. Scene Type & Context: Indoor/outdoor, room type, time of day
4. Lighting Conditions: Light sources, lighting quality
5. Atmosphere / Weather / Emotional Tone: Mood, feeling, atmosphere
6. Descriptive Object Attributes: Colors, sizes, textures
7. Characters / Entities: People or animals

Text: "{text}"

{self.few_shot_examples}

Now analyze the given text. Return ONLY valid JSON in this exact format:
{{
  "Key Objects / Landmarks": [{{"name": "object", "importance": 1-5, "reason": "brief"}}],
  "Spatial Relationships & Layout": [{{"description": "relation", "importance": 1-5}}],
  "Scene Type & Context": [{{"description": "type", "importance": 1-5}}],
  "Lighting Conditions": [{{"name": "light", "importance": 1-5}}],
  "Atmosphere / Weather / Emotional Tone": [{{"description": "mood", "importance": 1-5}}],
  "Descriptive Object Attributes (Color, Size, Texture)": [{{"name": "attribute", "importance": 1-5}}],
  "Characters / Entities": [{{"name": "character", "importance": 1-5}}]
}}

JSON Output:"""
        
        try:
            # Call Mistral API (Ollama format)
            response = requests.post(
                self.api_url,
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "temperature": 0.1,
                    "format": "json"
                },
                timeout=self.timeout
            )
            
            if response.status_code == 200:
                result = response.json()
                output_text = result.get('response', '')
                
                # Parse JSON from response
                elements = self._parse_llm_output(output_text)
                return elements
            else:
                print(f"⚠ LLM API error: {response.status_code}")
                return self._get_empty_structure()
                
        except requests.exceptions.RequestException as e:
            print(f"⚠ LLM connection error: {e}")
            print("  Using fallback extraction...")
            return self._fallback_extraction(text)
        except Exception as e:
            print(f"⚠ LLM extraction error: {e}")
            return self._get_empty_structure()
    
    def _parse_llm_output(self, output: str) -> Dict[str, List[Dict]]:
        """Parse JSON output from LLM"""
        try:
            # Clean the output
            output = output.strip()
            
            # Try to find JSON in the output
            if '{' in output:
                start = output.index('{')
                end = output.rindex('}') + 1
                json_str = output[start:end]
                
                elements = json.loads(json_str)
                
                # Ensure all categories exist
                default_structure = self._get_empty_structure()
                for key in default_structure:
                    if key not in elements:
                        elements[key] = []
                
                return elements
            else:
                return self._get_empty_structure()
                
        except json.JSONDecodeError as e:
            print(f"⚠ JSON parse error: {e}")
            return self._get_empty_structure()
    
    def _get_empty_structure(self) -> Dict[str, List]:
        """Return empty element structure"""
        return {
            "Key Objects / Landmarks": [],
            "Spatial Relationships & Layout": [],
            "Scene Type & Context": [],
            "Lighting Conditions": [],
            "Atmosphere / Weather / Emotional Tone": [],
            "Descriptive Object Attributes (Color, Size, Texture)": [],
            "Characters / Entities": []
        }
    
    def _fallback_extraction(self, text: str) -> Dict[str, List[Dict]]:
        """Fallback extraction if LLM fails (uses simple pattern matching)"""
        print("  Using pattern-based fallback...")
        # Use statistical method as fallback
        stat_extractor = StatisticalExtractor()
        return stat_extractor.extract_elements(text)
    
    def rank_elements(self, elements: Dict[str, List[Dict]]) -> List[Tuple[str, float]]:
        """Rank elements by LLM-assigned importance"""
        ranked = []
        for category, items in elements.items():
            for item in items:
                name = item.get('name', item.get('description', 'Unknown'))
                importance = item.get('importance', 3)
                
                # LLM importance is already semantic, so weight it heavily
                score = importance
                ranked.append((name, score))
        
        ranked.sort(key=lambda x: x[1], reverse=True)
        return ranked


# Continue in next file...
