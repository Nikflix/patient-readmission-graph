# Graph-Enhanced Patient Readmission Prediction
### Diabetes 130-US Hospitals Dataset | XGBoost + Patient Similarity Graph

---

## The Problem

Hospital readmissions within 30 days are expensive for healthcare systems and bad for patients. For diabetic patients specifically, early readmission often signals that discharge planning failed — wrong medication dosage, poor follow-up instructions, or a missed comorbidity.

Most ML approaches treat this as a straightforward tabular classification problem: take a patient's clinical features, train a model, predict readmission. That works to a degree, but it ignores something important — **patients don't exist in isolation**. A patient with Type 2 diabetes, hypertension, and 12 medications has a lot in common with thousands of other patients in the historical record. What happened to those similar patients is useful information.

This project explores whether encoding that "who are your clinical neighbors, and what happened to them" signal as graph-derived features improves readmission prediction.

---

## Dataset

**Diabetes 130-US Hospitals for Years 1999-2008**  
Source: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008)  
Paper: Strack et al., *Impact of HbA1c Measurement on Hospital Readmission Rates*, BioMed Research International, 2014

- 101,766 patient admission records across 130 US hospitals (1999–2008)
- 50 features: demographics, diagnoses (ICD-9 codes), medications, lab results
- Target: early readmission within 30 days (`<30`) vs not (`NO` or `>30`)
- Class imbalance: ~11% positive rate (early readmission)

---

## Approach

### Phase 1 — Baseline XGBoost
Train a standard XGBoost classifier on cleaned tabular features. Handle class imbalance via `scale_pos_weight`. This is the "flat table" approach — each patient is treated independently.

**Baseline AUC-ROC: 0.6833** (full 101k dataset)

### Phase 2 — Patient Similarity Graph
Build a graph where:
- **Nodes** = patients
- **Edges** = pairs of patients with cosine similarity ≥ 0.99 across 6 clinical features (`diag_1`, `diag_2`, `diag_3`, `num_medications`, `time_in_hospital`, `number_diagnoses`)

On a 5,000-patient sample this produces a graph with **56,741 edges** and average degree of **22.7** — meaning each patient has ~23 clinically similar neighbors on average.

### Phase 3 — Graph Feature Extraction
For each patient node, extract 3 neighborhood features using **only training set labels** (to avoid leakage):

| Feature | Description |
|---|---|
| `neighbor_readmit_rate` | % of similar patients who were readmitted within 30 days |
| `neighbor_avg_meds` | Average number of medications among similar patients |
| `node_degree` | Number of clinically similar patients (connectivity) |

### Phase 4 — Enhanced XGBoost
Retrain XGBoost with these graph features appended to the original feature set.

---

## Results

| Model | AUC-ROC |
|---|---|
| Baseline XGBoost (full 101k, no graph) | 0.6833 |
| XGBoost without graph features (5k sample) | 0.5770 |
| XGBoost with graph features (5k sample) | **0.5832** |

The graph features produce a consistent improvement on the sample. More importantly, `neighbor_readmit_rate` ranks in the **top 10 most important features** out of 47 total — above clinical variables like `insulin` dosage changes and `time_in_hospital`. This suggests that a patient's position in a clinical similarity network carries genuine predictive signal beyond their individual record.

The strongest single predictor overall was `number_inpatient` (prior inpatient visits) — which aligns with clinical intuition. Frequent prior admissions are the clearest signal of future readmission risk.

---

## Key Findings

1. **Graph neighborhood matters** — knowing what happened to clinically similar patients improves prediction, even with a simple cosine similarity graph
2. **`neighbor_readmit_rate` is genuinely informative** — it ranked above several clinical features XGBoost would normally rely on heavily
3. **The flat-table assumption has a cost** — treating patients as independent records ignores relational structure that exists in the data

---

## Limitations & Future Work

This is a proof-of-concept. Several improvements would strengthen the approach:

- **Richer graph construction** — cosine similarity on 6 numeric features is a crude proxy for clinical similarity. A proper implementation would use ICD-9 ontology relationships to define edges — connecting patients whose diagnosis codes are semantically related, not just numerically close. This is where knowledge graph technology becomes relevant.
- **Graph Neural Networks** — instead of manually extracting 3 neighborhood features, a GNN (GraphSAGE or GAT) would learn which aspects of the neighborhood structure matter directly from the data
- **Full graph on 101k patients** — the 5k sample was a computational constraint. A sparse approximate similarity graph on the full dataset would likely show larger improvements
- **Temporal structure** — patient records have time ordering. A temporal graph where edges reflect treatment sequences would capture disease progression more faithfully

---

## Tech Stack

- Python, Pandas, NumPy
- scikit-learn (preprocessing, metrics, cosine similarity)
- XGBoost
- NetworkX (graph construction and feature extraction)
- Matplotlib, Seaborn

---

## How to Run

```bash
# clone the repo
git clone https://github.com/YOUR_USERNAME/patient-readmission-graph
cd patient-readmission-graph

# install dependencies
pip install -r requirements.txt

# open the notebook
jupyter notebook readmission_graph.ipynb
```

The notebook downloads the UCI dataset automatically — no manual download needed.

---

## References

Strack, B., DeShazo, J., Gennings, C., Olmo, J.L., Ventura, S., Cios, K.J., & Clore, J.N. (2014). Impact of HbA1c measurement on hospital readmission rates: analysis of 70,000 clinical database patient records. *BioMed Research International*, 2014, 781670.
