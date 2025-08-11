from util import *
# Add your import statements here
from collections import defaultdict
import math
import numpy as np
import gensim



class InformationRetrieval():

	def __init__(self):
		self.index = None
		self.term_count = None
		self.idf = None
		self.term_index = None
		self.doc_index = None
		self.doc_length = None

	def buildIndex(self, processedDocs, epochs = 50, vector_size = 500, min_count=1):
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

		self.train_corpus = processedDocs
		self.model = gensim.models.doc2vec.Doc2Vec(vector_size=vector_size, min_count=min_count)
		self.model.build_vocab(self.train_corpus)
		self.model.train(self.train_corpus, total_examples=self.model.corpus_count, epochs=epochs)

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
			qvector = self.model.infer_vector(query)
			sims = self.model.dv.most_similar([qvector], topn=len(self.model.dv))
			rank = [docid for docid, sim in sims]
			doc_IDs_ordered.append(rank)
		return doc_IDs_ordered

if __name__ == "__main__":

	import argparse
	# Create an argument parser
	parser = argparse.ArgumentParser(description='main.py')

	# Tunable parameters as external arguments
	parser.add_argument('-dataset', default = "cranfield/", 
						help = "Path to the dataset folder")
	parser.add_argument('-out_folder', default = "output/", 
						help = "Path to output folder")
	parser.add_argument('-segmenter', default = "punkt",
	                    help = "Sentence Segmenter Type [naive|punkt]")
	parser.add_argument('-tokenizer',  default = "ptb",
	                    help = "Tokenizer Type [naive|ptb]")
	parser.add_argument('-custom', action = "store_true", 
						help = "Take custom query as input")
	
	# Parse the input arguments
	args = parser.parse_args()

	from main_doc2vec import SearchEngine
	# Create an instance of the Search Engine
	searchEngine = SearchEngine(args)

	# Read documents
	import json
	docs_json = json.load(open(args.dataset + "cran_docs.json", 'r'))[:]
	doc_ids, docs = [item["id"] for item in docs_json], \
							[item["body"] for item in docs_json]
	# Process documents
	processedDocs = searchEngine.preprocessDocs(docs, doc_ids)

	# Build document index
	searchEngine.informationRetriever.buildIndex(processedDocs, epochs=2, vector_size=3)
	t = searchEngine.informationRetriever

	# Rank the documents for each query
	# doc_IDs_ordered = self.informationRetriever.rank(processedQueries)
	q = ["which is the best game? an what about the game?", "what is earch's age?"]
	processedQuery = searchEngine.preprocessQueries(q)
	r = t.rank(processedQuery)




