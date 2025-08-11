## Checklist

VSM-1 IR SYSTEM (DONE)
VSM-2 IR SYSTEM (DONE)
LSA IR SYSTEM (DONE)
ESA IR SYSTEM (DONE)
DOC2VEC IR SYSTEM (DONE)

AUTOCOMPLETION MODEL (DONE)
SPELLING CHECKER (DONE)


Hypothesis (Semantic Gap Reduction): LSA (A1) is better than basic VSM (A2) with respect to Mean Average Precision (MAP) (E) in document retrieval (T) on 
                                    the Cranfield dataset (D) under the assumption that documents with similar topics may not share exact keywords (A).

Rationale: VSM fails when semantically related words differ lexically (e.g., "car" vs "automobile"). 
           LSA captures latent structure in term-document matrices.

Null Hypothesis (H0):  LSA (A1) performs better than VSM (A2) in terms of MAP (E) on the Cranfield dataset (D) under assumption A.
Formally: MAP_LSA > MAP_VSM


Alternate Hypothesis (H1): LSA (A1) performs no better than or equal to VSM (A2) in terms of MAP (E) on the Cranfield dataset (D) under assumption A.
Formally: MAP_LSA ≤ MAP_VSM
