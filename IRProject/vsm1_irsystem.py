from util import *
# Add your import statements here
from collections import defaultdict
import math
import numpy as np



class InformationRetrieval():

	def __init__(self):
		self.index = None
		self.term_count = None
		self.idf = None
		self.term_index = None
		self.doc_index = None
		self.doc_length = None

	def buildIndex(self, docs, docIDs):
		"""
		Builds the document index in terms of the document
		IDs and stores it in the 'index' class variable

		Parameters
		----------
		arg1 : list
			A list of lists of lists where each sub-list is
			a document and each sub-sub-list is a sentence of the document
		arg2 : list
			A list of integers denoting IDs of the documents
		Returns
		-------
		None
		"""

		index = None

		#Fill in code here
		terms = list(set([token for doc in docs for sentence in doc for token in sentence])) # Unique terms

		# Number of documents
		doc_count = len(docs) # D

		# Number of terms in vocabulary
		term_count = len(terms) # N

		# Create indexes for terms and documnets, for easier access of positions
		term_index = {term: i for i, term in enumerate(terms)}
		doc_index = {id: i for i, id in enumerate(docIDs)}

		# Create a term-document matrix which stores the frequency of words per document
		term_doc_matrix = np.zeros((term_count, doc_count)) # N x D

		# Number of documnets a terms has appeared in
		term_doc_freq = [set() for i in range(term_count)] 

		# Fill in the term-document matrix
		for doc, id in zip(docs, docIDs):
			for sentence in doc:
				for token in sentence:
					term_doc_matrix[term_index[token], doc_index[id]] += 1
					term_doc_freq[term_index[token]].add(id)
		idf_vals = np.array([math.log(doc_count/len(d)) for d in term_doc_freq])
		tf_idf_matrix = term_doc_matrix * idf_vals[:, np.newaxis]

		self.index = tf_idf_matrix
		self.term_count = term_count
		self.doc_index = doc_index
		self.idf = idf_vals
		self.term_index = term_index
		self.doc_length = np.linalg.norm(tf_idf_matrix, axis=0)

	def rank(self, queries):
		"""
		Rank the documents according to relevance for each query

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

		#Fill in code here
		for query in queries:

			# Create the Tf-IDF vector of query
			query_repr = np.zeros(self.term_count)
			for sentence in query:
				for token in sentence:
					if token in self.term_index: # Avoid unseen terms in queries
						query_repr[self.term_index[token]] += 1
			tf_idf_query = query_repr * self.idf

			# Query length
			query_length = np.linalg.norm(tf_idf_query)

			# Cosine similarity between query and documents
			doc_query_norm = np.sum(self.index * tf_idf_query[:, np.newaxis], axis=0)
			denominator = query_length * self.doc_length + 1e-4
			cosine_sim = doc_query_norm / denominator

			# Order the documents based on the cosine similarity values
			doc_IDs_ordered_per_query = sorted(list(self.doc_index.keys()), key=lambda x:cosine_sim[self.doc_index[x]], reverse=True)
			doc_IDs_ordered.append(doc_IDs_ordered_per_query)
	
		return doc_IDs_ordered




