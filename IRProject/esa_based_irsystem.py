from util import *
from collections import defaultdict
import math
import numpy as np
from scipy.sparse import csr_matrix, lil_matrix
from scipy.sparse.linalg import norm


class ESAInformationRetrieval():

    def __init__(self):
        self.index = None
        self.term_count = None
        self.idf = None
        self.term_index = None
        self.doc_index = None
        self.concept_index = None
        self.concept_doc_matrix = None  # Matrix for concept to document mapping
        self.doc_length = None
        self.concepts = None  # List of concepts from the corpus
        self.num_concepts = None  # Number of concepts used

    def buildIndex(self, docs, docIDs, num_concepts=100):
        """
        Builds the document index using Explicit Semantic Analysis (ESA)

        Parameters
        ----------
        arg1 : list
            A list of lists of lists where each sub-list is
            a document and each sub-sub-list is a sentence of the document
        arg2 : list
            A list of integers denoting IDs of the documents
        arg3 : int, optional
            Number of top concepts to retain (default 100)
        Returns
        -------
        None
        """

        terms = list(set([token for doc in docs for sentence in doc for token in sentence]))  # Unique terms

        # Number of documents
        doc_count = len(docs)  # D

        # Number of terms in vocabulary
        term_count = len(terms)  # N

        # Create indexes for terms and documents, for easier access of positions
        term_index = {term: i for i, term in enumerate(terms)}
        doc_index = {id: i for i, id in enumerate(docIDs)}

        # Create a term-document matrix which stores the frequency of words per document
        term_doc_matrix = np.zeros((term_count, doc_count))  # N x D

        # Number of documents a terms has appeared in
        term_doc_freq = [set() for i in range(term_count)]

        # Fill in the term-document matrix
        for doc_idx, (doc, id) in enumerate(zip(docs, docIDs)):
            for sentence in doc:
                for token in sentence:
                    term_doc_matrix[term_index[token], doc_index[id]] += 1
                    term_doc_freq[term_index[token]].add(id)
        
        # Calculate IDF values
        idf_vals = np.array([math.log(doc_count/len(d)) for d in term_doc_freq])
        
        # Apply TF-IDF weighting to term-document matrix
        tf_idf_matrix = term_doc_matrix * idf_vals[:, np.newaxis]
        
        # In ESA, each document is treated as a concept
        # To improve efficiency, we'll use a subset of documents as concepts
        # In a real-world scenario, we'd use an external knowledge base (e.g., Wikipedia)
        
        # Adjust number of concepts if there are fewer documents
        self.num_concepts = min(num_concepts, doc_count)
        
        # We'll use the documents themselves as concepts
        # In practice, we would use a knowledge base such as Wikipedia articles
        self.concepts = docIDs[:self.num_concepts]
        self.concept_index = {concept: i for i, concept in enumerate(self.concepts)}
        
        # Create a term-concept matrix (in practice, this would be derived from a knowledge base)
        # Here we're using the term-document matrix for the first num_concepts documents
        term_concept_matrix = tf_idf_matrix[:, :self.num_concepts]
        
        # For each document, calculate its ESA representation (vector of concept weights)
        # This is done by multiplying the document's term vector by the term-concept matrix
        concept_doc_matrix = np.zeros((self.num_concepts, doc_count))
        
        for doc_idx, (doc, id) in enumerate(zip(docs, docIDs)):
            # Calculate the term frequency vector for this document
            term_freq = np.zeros(term_count)
            for sentence in doc:
                for token in sentence:
                    term_freq[term_index[token]] += 1
            
            # Apply IDF weighting
            tf_idf_vec = term_freq * idf_vals
            
            # Calculate concept weights by multiplying with term-concept matrix
            # This represents the document in concept space
            concept_weights = term_concept_matrix.T @ tf_idf_vec
            
            # Store the concept weights for this document
            concept_doc_matrix[:, doc_idx] = concept_weights
        
        # Normalize the concept-document vectors for cosine similarity calculations
        doc_length = np.linalg.norm(concept_doc_matrix, axis=0)
        # Avoid division by zero
        doc_length[doc_length == 0] = 1e-10
        
        # Store variables for later use
        self.index = concept_doc_matrix  # Documents in concept space
        self.term_count = term_count
        self.doc_index = doc_index
        self.idf = idf_vals
        self.term_index = term_index
        self.concept_doc_matrix = concept_doc_matrix
        self.doc_length = doc_length
        self.concept_index = {concept: i for i, concept in enumerate(self.concepts)}
        
        # For mapping queries to concept space, we need the term-concept matrix
        self.term_concept_matrix = term_concept_matrix

    def rank(self, queries):
        """
        Rank the documents according to relevance for each query using ESA

        Parameters
        ----------
        arg1 : list
            A list of lists of lists where each sub-list is a query and
            each sub-sub-list is a sentence of the query
        

        Returns
        -------
        list
            A list of lists of integers where the ith sub-list is a list of IDs
            of documents in their predicted order of relevance to the ith query
        """

        doc_IDs_ordered = []

        for query in queries:
            # Create the TF vector of query
            query_repr = np.zeros(self.term_count)
            for sentence in query:
                for token in sentence:
                    if token in self.term_index:  # Avoid unseen terms in queries
                        query_repr[self.term_index[token]] += 1
            
            # Apply IDF weighting to query terms
            tf_idf_query = query_repr * self.idf
            
            # Project query vector into concept space
            # This is done by multiplying query's term vector with term-concept matrix
            query_concept = self.term_concept_matrix.T @ tf_idf_query
            
            # Query length in concept space
            query_length = np.linalg.norm(query_concept)
            if query_length == 0:
                query_length = 1e-10  # Avoid division by zero
            
            # Cosine similarity between query and documents in concept space
            # Numerator of cosine similarity
            doc_query_norm = np.sum(self.concept_doc_matrix * query_concept[:, np.newaxis], axis=0)
            # Denominator of cosine similarity
            denominator = query_length * self.doc_length
            cosine_sim = doc_query_norm / denominator
            
            # Order the documents based on the cosine similarity values
            doc_IDs_ordered_per_query = sorted(list(self.doc_index.keys()), 
                                              key=lambda x: cosine_sim[self.doc_index[x]], 
                                              reverse=True)
            doc_IDs_ordered.append(doc_IDs_ordered_per_query)
    
        return doc_IDs_ordered

    def get_concept_weights(self, doc_id):
        """
        Returns the concept weights for a given document

        Parameters
        ----------
        doc_id : int
            The ID of the document

        Returns
        -------
        dict
            A dictionary mapping concept IDs to their weights for this document
        """
        if doc_id not in self.doc_index:
            return {}

        doc_idx = self.doc_index[doc_id]
        weights = {}
        for concept_id, concept_idx in self.concept_index.items():
            weight = self.concept_doc_matrix[concept_idx, doc_idx]
            weights[concept_id] = weight

        return weights

    def get_top_concepts(self, doc_id, n=10):
        """
        Returns the top n concepts for a given document

        Parameters
        ----------
        doc_id : int
            The ID of the document
        n : int, optional
            Number of top concepts to return (default 10)

        Returns
        -------
        list
            A list of tuples (concept_id, weight) sorted by weight in descending order
        """
        weights = self.get_concept_weights(doc_id)
        sorted_weights = sorted(weights.items(), key=lambda x: x[1], reverse=True)
        return sorted_weights[:n]
