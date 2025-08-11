from util import *

# Add your import statements here
from collections import defaultdict
from math import log2




class Evaluation():

	def queryPrecision(self, query_doc_IDs_ordered, query_id, true_doc_IDs, k):
		"""
		Computation of precision of the Information Retrieval System
		at a given value of k for a single query

		Parameters
		----------
		arg1 : list
			A list of integers denoting the IDs of documents in
			their predicted order of relevance to a query
		arg2 : int
			The ID of the query in question
		arg3 : list
			The list of IDs of documents relevant to the query (ground truth)
		arg4 : int
			The k value

		Returns
		-------
		float
			The precision value as a number between 0 and 1
		"""

		precision = 0.0

		#Fill in code here
		# Get number of relevant documents correctly fetched
		correct = sum(1 for id in query_doc_IDs_ordered[:k] if id in true_doc_IDs)

		# Divide by number of documents fetched if greater than zero
		if len(query_doc_IDs_ordered[:k]) > 0:
			precision = correct / len(query_doc_IDs_ordered[:k])

		return precision


	def meanPrecision(self, doc_IDs_ordered, query_ids, qrels, k):
		"""
		Computation of precision of the Information Retrieval System
		at a given value of k, averaged over all the queries
		Parameters
		----------
		arg1 : list
			A list of lists of integers where the ith sub-list is a list of IDs
			of documents in their predicted order of relevance to the ith query
		arg2 : list
			A list of IDs of the queries for which the documents are ordered
		arg3 : list
			A list of dictionaries containing document-relevance
			judgements - Refer cran_qrels.json for the structure of each
			dictionary
		arg4 : int
			The k value

		Returns
		-------
		float
			The mean precision value as a number between 0 and 1
		"""
		meanPrecision = 0.0
		#Fill in code here

		# Create a dictionary which has query_id as key and relevant docs as a list of values
		q_rel_dict = defaultdict(list) 
		for d in qrels:
			q_rel_dict[int(d["query_num"])].append(int(d["id"]))
		
		total_precision = 0
		num_queries = len(query_ids)

		# Loop through all the queries and collect precision
		for i, query_id in enumerate(query_ids):
			total_precision += self.queryPrecision(doc_IDs_ordered[i], query_id, q_rel_dict[query_id], k)
		
		# Divide by number of queries if greater than zero
		if num_queries > 0:
			meanPrecision = total_precision/num_queries

		return meanPrecision

	
	def queryRecall(self, query_doc_IDs_ordered, query_id, true_doc_IDs, k):
		"""
		Computation of recall of the Information Retrieval System
		at a given value of k for a single query

		Parameters
		----------
		arg1 : list
			A list of integers denoting the IDs of documents in
			their predicted order of relevance to a query
		arg2 : int
			The ID of the query in question
		arg3 : list
			The list of IDs of documents relevant to the query (ground truth)
		arg4 : int
			The k value

		Returns
		-------
		float
			The recall value as a number between 0 and 1
		"""

		recall = 0.0

		#Fill in code here
		# Get number of relevant documents correctly fetched
		correct = sum(1 for id in query_doc_IDs_ordered[:k] if id in true_doc_IDs)

		# Number of truly relevant documents
		if len(true_doc_IDs) > 0:
			recall = correct / len(true_doc_IDs)

		return recall


	def meanRecall(self, doc_IDs_ordered, query_ids, qrels, k):
		"""
		Computation of recall of the Information Retrieval System
		at a given value of k, averaged over all the queries

		Parameters
		----------
		arg1 : list
			A list of lists of integers where the ith sub-list is a list of IDs
			of documents in their predicted order of relevance to the ith query
		arg2 : list
			A list of IDs of the queries for which the documents are ordered
		arg3 : list
			A list of dictionaries containing document-relevance
			judgements - Refer cran_qrels.json for the structure of each
			dictionary
		arg4 : int
			The k value

		Returns
		-------
		float
			The mean recall value as a number between 0 and 1
		"""

		meanRecall = 0.0

		#Fill in code here

		# Create a dictionary which has query_id as key and relevant docs as a list of values
		q_rel_dict = defaultdict(list)
		for d in qrels:
			q_rel_dict[int(d["query_num"])].append(int(d["id"]))
		
		total_recall = 0
		num_queries = len(query_ids)

		# Loop through all the queries and collect recall
		for i, query_id in enumerate(query_ids):
			total_recall += self.queryRecall(doc_IDs_ordered[i], query_id, q_rel_dict[query_id], k)
		
		# Divide by number of queries if greater than zero
		if num_queries > 0:
			meanRecall = total_recall/num_queries

		return meanRecall


	def queryFscore(self, query_doc_IDs_ordered, query_id, true_doc_IDs, k):
		"""
		Computation of fscore of the Information Retrieval System
		at a given value of k for a single query

		Parameters
		----------
		arg1 : list
			A list of integers denoting the IDs of documents in
			their predicted order of relevance to a query
		arg2 : int
			The ID of the query in question
		arg3 : list
			The list of IDs of documents relevant to the query (ground truth)
		arg4 : int
			The k value

		Returns
		-------
		float
			The fscore value as a number between 0 and 1
		"""

		fscore = 0.0

		#Fill in code here

		# Get precision
		precision = self.queryPrecision(query_doc_IDs_ordered, query_id, true_doc_IDs, k)
		# Get recall
		recall = self.queryRecall(query_doc_IDs_ordered, query_id, true_doc_IDs, k)

		# Calculate f1 score 
		if precision + recall > 0:
			fscore = 2 * precision * recall / (precision + recall)

		return fscore


	def meanFscore(self, doc_IDs_ordered, query_ids, qrels, k):
		"""
		Computation of fscore of the Information Retrieval System
		at a given value of k, averaged over all the queries

		Parameters
		----------
		arg1 : list
			A list of lists of integers where the ith sub-list is a list of IDs
			of documents in their predicted order of relevance to the ith query
		arg2 : list
			A list of IDs of the queries for which the documents are ordered
		arg3 : list
			A list of dictionaries containing document-relevance
			judgements - Refer cran_qrels.json for the structure of each
			dictionary
		arg4 : int
			The k value
		
		Returns
		-------
		float
			The mean fscore value as a number between 0 and 1
		"""

		meanFscore = 0.0

		#Fill in code here

		# Create a dictionary which has query_id as key and relevant docs as a list of values
		q_rel_dict = defaultdict(list)
		for d in qrels:
			q_rel_dict[int(d["query_num"])].append(int(d["id"]))

		total_f1 = 0
		num_queries = len(query_ids)

		# Loop through all the queries and collect Fscore
		for i, query_id in enumerate(query_ids):
			total_f1 += self.queryFscore(doc_IDs_ordered[i], query_id, q_rel_dict[query_id], k)
		
		# Divide by number of queries if greater than zero
		if num_queries > 0:
			meanFscore = total_f1/num_queries

		return meanFscore
	

	def queryNDCG(self, query_doc_IDs_ordered, query_id, true_doc_IDs, k):
		"""
		Computation of nDCG of the Information Retrieval System
		at given value of k for a single query

		Parameters
		----------
		arg1 : list
			A list of integers denoting the IDs of documents in
			their predicted order of relevance to a query
		arg2 : int
			The ID of the query in question
		arg3 : list # Updated
			The list of dictionary "ID: relevance" of documents relevant to the query (ground truth)
		arg4 : int
			The k value

		Returns
		-------
		float
			The nDCG value as a number between 0 and 1
		"""

		nDCG = 0.0

		#Fill in code here
		count = min([k, len(query_doc_IDs_ordered), len(true_doc_IDs)])

		# Calculate DCG value
		DCG = 0.0
		for i, doc_id in enumerate(query_doc_IDs_ordered[:count]):
			if doc_id in true_doc_IDs:
				DCG += (true_doc_IDs[doc_id] / log2(i+2))
		
		# Calculate IDCG value
		IDCG = 0.0
		relevance_sorted = sorted(true_doc_IDs.values(), reverse=True)[:count]
		for i, rel in enumerate(relevance_sorted):
			IDCG += (rel / log2(i+2))

		# Calculate NDCG value
		if IDCG > 0:
			nDCG = DCG/IDCG
		return nDCG


	def meanNDCG(self, doc_IDs_ordered, query_ids, qrels, k):
		"""
		Computation of nDCG of the Information Retrieval System
		at a given value of k, averaged over all the queries

		Parameters
		----------
		arg1 : list
			A list of lists of integers where the ith sub-list is a list of IDs
			of documents in their predicted order of relevance to the ith query
		arg2 : list
			A list of IDs of the queries for which the documents are ordered
		arg3 : list
			A list of dictionaries containing document-relevance
			judgements - Refer cran_qrels.json for the structure of each
			dictionary
		arg4 : int
			The k value

		Returns
		-------
		float
			The mean nDCG value as a number between 0 and 1
		"""

		meanNDCG = 0.0

		#Fill in code here

		# Create a dictionary of dictionaries which has query_id as key and doc_id:relevance_score dictionary as value
		q_doc_id_rel = defaultdict(dict)
		for d in qrels:
			q_doc_id_rel[int(d["query_num"])][int(d["id"])] = 5 - int(d["position"])

		totalNDCG = 0.0
		num_queries = len(query_ids)

		# Loop through all the queries and collect NDCG
		for i, query_id in enumerate(query_ids):
			totalNDCG += self.queryNDCG(doc_IDs_ordered[i], query_id, q_doc_id_rel[query_id], k)

		# Divide by number of queries if greater than zero
		if num_queries > 0:
			meanNDCG = totalNDCG / num_queries

		return meanNDCG


	def queryAveragePrecision(self, query_doc_IDs_ordered, query_id, true_doc_IDs, k):
		"""
		Computation of average precision of the Information Retrieval System
		at a given value of k for a single query (the average of precision@i
		values for i such that the ith document is truly relevant)

		Parameters
		----------
		arg1 : list
			A list of integers denoting the IDs of documents in
			their predicted order of relevance to a query
		arg2 : int
			The ID of the query in question
		arg3 : list
			The list of documents relevant to the query (ground truth)
		arg4 : int
			The k value

		Returns
		-------
		float
			The average precision value as a number between 0 and 1
		"""

		avgPrecision = 0.0

		#Fill in code here
		total_precision = 0
		rel_count = 0

		# Calculate Total precision every time a relevant document comes up
		for i, doc_id in enumerate(query_doc_IDs_ordered[:k]):
			if doc_id in true_doc_IDs:
				rel_count += 1
				total_precision += (rel_count / (i+1))

		if len(true_doc_IDs) > 0:
			avgPrecision = total_precision / len(true_doc_IDs)

		return avgPrecision


	def meanAveragePrecision(self, doc_IDs_ordered, query_ids, q_rels, k):
		"""
		Computation of MAP of the Information Retrieval System
		at given value of k, averaged over all the queries

		Parameters
		----------
		arg1 : list
			A list of lists of integers where the ith sub-list is a list of IDs
			of documents in their predicted order of relevance to the ith query
		arg2 : list
			A list of IDs of the queries
		arg3 : list
			A list of dictionaries containing document-relevance
			judgements - Refer cran_qrels.json for the structure of each
			dictionary
		arg4 : int
			The k value

		Returns
		-------
		float
			The MAP value as a number between 0 and 1
		"""

		meanAveragePrecision = 0.0

		#Fill in code here

		# Create a dictionary which has query_id as key and relevant docs as a list of values
		q_rel_dict = defaultdict(list)
		for d in q_rels:
			q_rel_dict[int(d["query_num"])].append(int(d["id"]))

		total_map = 0
		num_queries = len(query_ids)

		# Loop through all the queries and collect Average Precision
		for i, query_id in enumerate(query_ids):
			total_map += self.queryAveragePrecision(doc_IDs_ordered[i], query_id, q_rel_dict[query_id], k)
		
		# Divide by number of queries if greater than zero
		if num_queries > 0:
			meanAveragePrecision = total_map/num_queries

		return meanAveragePrecision

