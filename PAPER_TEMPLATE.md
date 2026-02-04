# Scientific Paper Template

## Title
Can Automated Methods Learn What Humans Find Important in Stories? A Human Comparison of Fiction Element Extraction Using Statistical, Transformer, and LLM Models

## Abstract (250 words)

**Background:** Story comprehension models propose that readers construct mental representations by extracting and hierarchically organizing narrative elements (Zwaan & Radvansky, 1998). While natural language processing systems increasingly automate element extraction via statistical, transformer, and large language model (LLM) architectures, human-system alignment on extraction and importance assignment remains empirically unquantified.

**Objective:** We evaluate correspondence between human judgments and three extraction paradigms across element identification and importance ranking tasks in fiction passages.

**Method:** Twenty-eight university students extracted and ranked story elements (objects, locations, atmospheric descriptors, lighting) from five controlled fiction passages (200-300 words each). We computed precision, recall, F1-score for extraction accuracy, Spearman's ρ for ranking correlation, and Fleiss' κ for inter-rater reliability. Human annotations were benchmarked against three computational approaches: rule-based statistical methods (TF-IDF + POS tagging), transformer-based dependency parsing (spaCy v3 with RoBERTa), and instruction-following LLMs (Mistral-7B-Instruct-v0.2).

**Results:** [After running your analysis, insert actual results here. Example format:]
Inter-rater reliability showed substantial agreement (Fleiss' κ = 0.68). LLM methods achieved highest alignment with human importance rankings (ρ = 0.62, p < 0.01), outperforming statistical (ρ = 0.43) and transformer approaches (ρ = 0.54). However, transformer methods demonstrated superior precision for concrete entity extraction (F1 = 0.71 vs. LLM F1 = 0.64), while LLMs excelled at atmospheric descriptor identification (F1 = 0.69 vs. Transformer F1 = 0.52).

**Contribution:** This study establishes the first empirical benchmark dataset for evaluating automated narrative extraction alignment with human comprehension priorities, revealing method-specific performance profiles that inform hybrid architecture design for educational reading comprehension systems.

**Keywords:** fiction analysis, element extraction, story comprehension, transformer models, large language models, human evaluation

---

## 1. Introduction

### 1.1 Motivation

Narrative comprehension involves constructing situation models through the extraction and prioritization of story elements (Zwaan et al., 1995). Recent advances in natural language processing have produced increasingly sophisticated methods for automating this extraction, from statistical approaches (Qaiser & Ali, 2018) to transformer-based models (Devlin et al., 2019) and instruction-tuned LLMs (Touvron et al., 2023). These systems are deployed in educational tools for reading comprehension support (Demszky et al., 2023), yet their alignment with human element importance judgments—a critical dimension of story understanding—remains unvalidated.

### 1.2 Research Gap

Despite documented performance of BERT-based NER (Li et al., 2020), spaCy's transformer pipelines (Honnibal et al., 2020), and LLM instruction-following (Ouyang et al., 2022), no controlled study quantifies correspondence between human importance assignments and automated extraction outputs across these architectural paradigms. This gap is significant: extraction accuracy (what can be found) differs from importance alignment (what matters for comprehension).

### 1.3 Research Questions

1. **RQ1:** How accurately do statistical, transformer, and LLM methods extract fiction elements compared to human annotations?
2. **RQ2:** To what extent do automated importance scores correlate with human importance rankings?
3. **RQ3:** Do different methods excel at different element types (concrete entities vs. atmospheric descriptors)?

### 1.4 Contributions

1. First empirical benchmark dataset (n=140 annotated passages) comparing human story element importance judgments against computational extraction
2. Quantification of extraction-importance dissociation across three architectural paradigms
3. Method-specific performance profiles informing hybrid system design
4. Validated evaluation protocol for narrative comprehension tools

---

## 2. Related Work

### 2.1 Narrative Comprehension Models

[Cite: Zwaan & Radvansky, 1998; van den Broek, 2010; recent computational narrative understanding papers from 2018-2024]

### 2.2 Automated Element Extraction

**Statistical Methods:** TF-IDF, rule-based systems (Qaiser & Ali, 2018)

**Transformer Models:** BERT (Devlin et al., 2019), RoBERTa (Liu et al., 2019), spaCy (Honnibal et al., 2020)

**Large Language Models:** GPT-3 (Brown et al., 2020), Llama 2 (Touvron et al., 2023), Mistral (Jiang et al., 2023)

### 2.3 Human Evaluation in NLP

[Cite: Recent papers on human evaluation of NLP systems, semantic similarity metrics (Reimers & Gurevych, 2019)]

---

## 3. Methodology

### 3.1 Participants

**Sample:** N = 28 university students (18-25 years old) from [Caribbean university name], recruited via course announcements.

**Inclusion criteria:** Native or fluent English speakers, normal or corrected-to-normal vision

**Ethical approval:** [IRB number/approval]

### 3.2 Materials

**Fiction Passages:** Five narrative excerpts (200-300 words each) from contemporary published fiction, controlled for syntactic complexity (Flesch-Kincaid Grade Level: 8-10), genre diversity, and element density.

**Annotation Interface:** Custom web-based tool with operational definitions for seven element categories:
1. Key Objects / Landmarks
2. Spatial Relationships & Layout  
3. Scene Type & Context
4. Lighting Conditions
5. Atmosphere / Weather / Emotional Tone
6. Descriptive Object Attributes
7. Characters / Entities

### 3.3 Procedure

**Phase 1 - Extraction (10 minutes/passage):**
- Read passage carefully
- Identify elements in each category
- Provide brief descriptions where applicable

**Phase 2 - Importance Ranking (5 minutes/passage):**
- Rate each extracted element on 7-point Likert scale
- Criterion: "How necessary is this element for understanding the scene?"
- Scale: 1 (not at all) to 7 (absolutely essential)

### 3.4 Automated Methods

**3.4.1 Statistical Baseline**
- TF-IDF vectorization (max_features=50)
- POS tagging (NLTK averaged_perceptron_tagger)
- Dependency pattern matching
- Rule-based importance scoring

**3.4.2 Transformer Method**  
- spaCy v3.7 (en_core_web_trf)
- RoBERTa-based NER (18 entity types)
- Dependency parsing for spatial relations
- Confidence scores as importance proxy

**3.4.3 LLM Method**
- Mistral-7B-Instruct-v0.2 via Ollama
- Structured prompting with few-shot examples
- JSON-formatted output
- Temperature = 0.1 for reproducibility

### 3.5 Evaluation Metrics

**Extraction Accuracy:**
- Precision = TP / (TP + FP)
- Recall = TP / (TP + FN)  
- F1-score (micro and macro-averaged)
- Semantic matching via sentence-BERT (threshold = 0.85)

**Ranking Correlation:**
- Spearman's ρ (primary metric)
- Kendall's τ (robustness check)
- Hypothesis: ρ > 0.5 (moderate correlation)

**Inter-Rater Reliability:**
- Fleiss' κ for categorical extraction
- Kendall's W for importance rankings
- Intraclass Correlation Coefficient (ICC)

**Statistical Testing:**
- Paired t-tests for method comparisons
- Cohen's d for effect sizes
- Bonferroni correction for multiple comparisons
- Significance threshold: α = 0.05

---

## 4. Results

### 4.1 Inter-Rater Reliability

Human annotators showed [substantial/moderate] agreement:
- Fleiss' κ = [0.XX] (95% CI: [0.XX, 0.XX])
- Kendall's W = [0.XX] (χ² = [XX.X], p < 0.001)

This establishes the upper bound for human-machine alignment.

### 4.2 Extraction Accuracy (RQ1)

**Table 1: Overall Extraction Performance**

| Method       | Precision | Recall | F1   | Elements Extracted |
|-------------|-----------|--------|------|-------------------|
| Statistical | 0.XXX     | 0.XXX  | 0.XXX| XX.X              |
| Transformer | 0.XXX     | 0.XXX  | 0.XXX| XX.X              |
| LLM         | 0.XXX     | 0.XXX  | 0.XXX| XX.X              |
| Human (mean)| -         | -      | -    | XX.X              |

[Insert Figure 1: Precision-Recall-F1 bar chart]

**Key Findings:**
- [Method X] achieved highest F1-score (F1 = X.XX)
- Significant difference between [Method A] and [Method B] (t(27) = X.XX, p < 0.01, d = 0.XX)

### 4.3 Category-Specific Performance

**Table 2: F1-Scores by Element Category**

| Category              | Statistical | Transformer | LLM   |
|----------------------|-------------|-------------|-------|
| Objects/Landmarks    | 0.XXX       | 0.XXX       | 0.XXX |
| Spatial Relations    | 0.XXX       | 0.XXX       | 0.XXX |
| Lighting             | 0.XXX       | 0.XXX       | 0.XXX |
| Atmosphere           | 0.XXX       | 0.XXX       | 0.XXX |
| Attributes           | 0.XXX       | 0.XXX       | 0.XXX |

[Insert Figure 2: Heatmap of category performance]

**Pattern Analysis:**
- Transformer methods excelled at concrete entities (F1 = X.XX)
- LLMs performed better on atmospheric descriptors (F1 = X.XX)
- Statistical methods showed consistent moderate performance across categories

### 4.4 Importance Ranking Correlation (RQ2)

**Table 3: Ranking Correlations with Human Judgments**

| Method       | Spearman ρ | p-value  | Kendall τ | Aligned Elements |
|-------------|-----------|----------|-----------|-----------------|
| Statistical | 0.XXX***  | p < 0.001| 0.XXX     | XX.X%           |
| Transformer | 0.XXX***  | p < 0.001| 0.XXX     | XX.X%           |
| LLM         | 0.XXX***  | p < 0.001| 0.XXX     | XX.X%           |

*Significance: *** p < 0.001, ** p < 0.01, * p < 0.05

[Insert Figure 3: Ranking correlation plot with confidence intervals]

**Hypothesis Testing:**
- H1 (ρ > 0.5 for LLM): [Supported/Not supported]
- Pairwise comparisons: [LLM vs Transformer significant at p < 0.01]

[Insert Figure 4: Scatter plots showing importance alignment]

### 4.5 Extraction-Importance Dissociation (RQ3)

Analysis reveals that high extraction recall does not guarantee importance alignment:
- [Method X] extracted [XX]% more elements but with lower importance correlation
- Negative correlation between recall and average element importance (r = -0.XX, p < 0.05)

[Insert Figure 5: Distribution of importance scores by method]

---

## 5. Discussion

### 5.1 Main Findings

Our results demonstrate that automated extraction alignment with human story comprehension varies significantly across methods and element types. Key findings:

1. **Method-Specific Strengths:** Transformer models excel at concrete entity extraction (confirming Li et al., 2020), while LLMs better capture semantic importance of atmospheric elements (supporting Ethayarajh, 2019).

2. **Extraction-Importance Gap:** High recall does not ensure importance alignment, suggesting that "more" extraction does not equal "better" comprehension support.

3. **Moderate Correlations:** Even the best-performing method achieved only moderate correlation (ρ = X.XX), indicating substantial room for improvement.

### 5.2 Theoretical Implications

These findings support a dual-process model of story comprehension:
- **Surface-level processing:** Successfully captured by transformer NER
- **Deep-level importance:** Requires semantic understanding better approximated by LLMs

### 5.3 Practical Applications

For educational reading tools:
- Use **transformer methods** for entity highlighting and relationship mapping
- Use **LLM methods** for importance-based content summarization  
- Implement **hybrid architectures** combining both approaches

### 5.4 Limitations

1. **Sample size:** n=28 limited statistical power for some comparisons
2. **Passage length:** 200-300 words may not represent longer narratives
3. **Genre:** Contemporary fiction only; generalization to other genres unknown
4. **Cultural context:** Caribbean university sample may affect element salience judgments
5. **LLM constraints:** Single model tested; newer models may perform differently

### 5.5 Future Directions

1. **Larger studies:** Increase sample size and passage diversity
2. **Longitudinal analysis:** Track how element importance changes across chapters
3. **Cross-cultural validation:** Test with diverse populations
4. **Hybrid systems:** Develop architectures combining transformer and LLM strengths
5. **Real-time applications:** Deploy in actual educational reading tools with A/B testing

---

## 6. Conclusion

This study provides the first empirical benchmark for evaluating automated fiction element extraction against human importance judgments. Our findings reveal that no single method optimally captures all aspects of human story comprehension, with transformer models excelling at concrete entity extraction while LLMs better approximate semantic importance. These method-specific performance profiles inform the design of hybrid educational NLP systems. The establishment of validated evaluation protocols and publicly available benchmark data advances the field toward human-centered narrative understanding tools.

---

## References

[Format according to your target journal's style - APA, IEEE, ACM, etc.]

Brown, T. B., Mann, B., Ryder, N., et al. (2020). Language Models are Few-Shot Learners. *NeurIPS 2020*.

Demszky, D., et al. (2023). Using Large Language Models in Psychology. *Nature Reviews Psychology*.

Devlin, J., Chang, M. W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. *NAACL 2019*.

Honnibal, M., Montani, I., Van Landeghem, S., & Boyd, A. (2020). spaCy: Industrial-strength Natural Language Processing in Python. *Software*.

Jiang, A. Q., et al. (2023). Mistral 7B. *arXiv preprint*.

Liu, Y., et al. (2019). RoBERTa: A Robustly Optimized BERT Pretraining Approach. *arXiv preprint*.

Ouyang, L., et al. (2022). Training language models to follow instructions with human feedback. *NeurIPS 2022*.

Qaiser, S., & Ali, R. (2018). Text Mining: Use of TF-IDF to Examine the Relevance of Words to Documents. *International Journal of Computer Applications*.

Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. *EMNLP 2019*.

Touvron, H., et al. (2023). Llama 2: Open Foundation and Fine-Tuned Chat Models. *arXiv preprint*.

Zwaan, R. A., & Radvansky, G. A. (1998). Situation models in language comprehension and memory. *Psychological Bulletin, 123*(2), 162-185.

---

## Appendix A: Fiction Passages

[Include your 5 fiction passages]

## Appendix B: Annotation Guidelines

[Include detailed instructions given to participants]

## Appendix C: Example Extractions

[Show side-by-side comparisons of human vs. automated extractions for one passage]

## Appendix D: Statistical Analysis Details

[Include full statistical test results, assumptions checking, etc.]

---

## Figures Caption List

- **Figure 1:** Precision, Recall, and F1-Score comparison across extraction methods
- **Figure 2:** Heatmap of F1-scores by element category and method
- **Figure 3:** Spearman's ρ correlation coefficients with significance indicators
- **Figure 4:** Scatter plots showing importance score alignment between human annotations and automated methods
- **Figure 5:** Distribution of importance ratings across methods
- **Figure 6:** Element extraction count comparison
- **Figure 7:** Confusion matrices for each method

---

## Tables Caption List

- **Table 1:** Overall extraction performance metrics
- **Table 2:** F1-scores by element category and method
- **Table 3:** Ranking correlation statistics with human judgments
- **Table 4:** Inter-rater reliability statistics for human annotators
