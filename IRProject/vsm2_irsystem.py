# from util import *
# from collections import defaultdict
# import math
# import numpy as np

# class InformationRetrieval():

#     def __init__(self):
#         self.index = None
#         self.term_count = None
#         self.idf = None
#         self.term_index = None
#         self.doc_index = None
#         self.doc_length = None

#     def buildIndex(self, docs, docIDs):
#         """
#         Builds the document index in terms of the document
#         IDs and stores it in the 'index' class variable
#         """

#         terms = list(set([token for doc in docs for sentence in doc for token in sentence]))
#         doc_count = len(docs)
#         term_count = len(terms)

#         term_index = {term: i for i, term in enumerate(terms)}
#         doc_index = {id: i for i, id in enumerate(docIDs)}

#         term_doc_matrix = np.zeros((term_count, doc_count))
#         doc_freq = np.zeros(term_count)

#         for doc, id in zip(docs, docIDs):
#             doc_seen_terms = set()
#             for sentence in doc:
#                 for token in sentence:
#                     idx = term_index[token]
#                     term_doc_matrix[idx, doc_index[id]] += 1
#                     doc_seen_terms.add(idx)
#             for idx in doc_seen_terms:
#                 doc_freq[idx] += 1

#         # Log-scaled TF
#         term_doc_matrix = 1 + np.log(term_doc_matrix, where=term_doc_matrix > 0)

#         # Smoothed IDF
#         idf_vals = np.log((1 + doc_count) / (1 + doc_freq)) + 1

#         # TF-IDF
#         tf_idf_matrix = term_doc_matrix * idf_vals[:, np.newaxis]

#         # Normalize document vectors
#         norms = np.linalg.norm(tf_idf_matrix, axis=0)
#         tf_idf_matrix[:, norms > 0] /= norms[norms > 0]

#         self.index = tf_idf_matrix
#         self.term_count = term_count
#         self.doc_index = doc_index
#         self.idf = idf_vals
#         self.term_index = term_index
#         self.doc_length = np.ones(doc_count)  # Now all vectors are normalized

#     def rank(self, queries):
#         """
#         Rank the documents according to relevance for each query
#         """

#         doc_IDs_ordered = []

#         for query in queries:
#             query_vec = np.zeros(self.term_count)

#             # Build TF vector for the query
#             for sentence in query:
#                 for token in sentence:
#                     if token in self.term_index:
#                         query_vec[self.term_index[token]] += 1

#             if not np.any(query_vec):
#                 # No overlapping tokens with corpus — assign empty ranking
#                 doc_IDs_ordered.append(list(self.doc_index.keys()))
#                 continue

#             # Apply log-scaling to query TF
#             query_tf = np.where(query_vec > 0, 1 + np.log(query_vec), 0)

#             # Apply the same IDF weighting as documents
#             tf_idf_query = query_tf * self.idf

#             # Normalize query vector
#             query_norm = np.linalg.norm(tf_idf_query)
#             if query_norm > 0:
#                 tf_idf_query /= query_norm

#             # Cosine similarity = dot product since both are normalized
#             similarity_scores = np.dot(self.index.T, tf_idf_query)

#             # Rank documents based on similarity scores
#             ranked_doc_ids = [doc_id for _, doc_id in sorted(
#                 zip(similarity_scores, self.doc_index.keys()),
#                 key=lambda x: x[0],
#                 reverse=True
#             )]

#             doc_IDs_ordered.append(ranked_doc_ids)

#         return doc_IDs_ordered

      
from util import *
from collections import defaultdict
import math
import numpy as np

class InformationRetrieval():

    def __init__(self, k1=1.5, b=0.75):
        self.index = None
        self.term_count = None
        self.idf = None
        self.term_index = None
        self.doc_index = None
        self.doc_lengths = None
        self.avg_doc_length = None
        self.k1 = k1
        self.b = b

    def buildIndex(self, docs, docIDs):
        terms = list(set([token for doc in docs for sentence in doc for token in sentence]))
        doc_count = len(docs)
        term_count = len(terms)

        term_index = {term: i for i, term in enumerate(terms)}
        doc_index = {id: i for i, id in enumerate(docIDs)}

        term_doc_matrix = np.zeros((term_count, doc_count))
        doc_lengths = np.zeros(doc_count)
        doc_freq = np.zeros(term_count)

        for doc, id in zip(docs, docIDs):
            doc_id_idx = doc_index[id]
            doc_len = 0
            doc_seen_terms = set()
            for sentence in doc:
                for token in sentence:
                    idx = term_index[token]
                    term_doc_matrix[idx, doc_id_idx] += 1
                    doc_seen_terms.add(idx)
                    doc_len += 1
            doc_lengths[doc_id_idx] = doc_len
            for idx in doc_seen_terms:
                doc_freq[idx] += 1

        idf_vals = np.log( (doc_count - doc_freq + 0.5) / (doc_freq + 0.5) + 1 )

        self.index = term_doc_matrix
        self.term_count = term_count
        self.doc_index = doc_index
        self.idf = idf_vals
        self.term_index = term_index
        self.doc_lengths = doc_lengths
        self.avg_doc_length = np.mean(doc_lengths)

    def rank(self, queries):
        doc_IDs_ordered = []

        for query in queries:
            query_tf = defaultdict(int)
            for sentence in query:
                for token in sentence:
                    if token in self.term_index:
                        query_tf[token] += 1

            scores = np.zeros(len(self.doc_index))

            for token, q_tf in query_tf.items():
                term_idx = self.term_index[token]
                idf = self.idf[term_idx]
                f_t_d = self.index[term_idx]
                dl = self.doc_lengths
                avg_dl = self.avg_doc_length

                denom = f_t_d + self.k1 * (1 - self.b + self.b * (dl / avg_dl))
                score_t = idf * ((f_t_d * (self.k1 + 1)) / (denom + 1e-8))  # added 1e-8 for numerical stability
                scores += score_t

            ranked_docs = sorted(self.doc_index.keys(),
                                 key=lambda x: scores[self.doc_index[x]],
                                 reverse=True)

            doc_IDs_ordered.append(ranked_docs)

        return doc_IDs_ordered
