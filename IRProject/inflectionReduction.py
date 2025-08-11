from util import *

# Add your import statements here
from nltk.stem import PorterStemmer



class InflectionReduction:

	def reduce(self, text):
		"""
		Stemming/Lemmatization

		Parameters
		----------
		arg1 : list
			A list of lists where each sub-list a sequence of tokens
			representing a sentence

		Returns
		-------
		list
			A list of lists where each sub-list is a sequence of
			stemmed/lemmatized tokens representing a sentence
		"""

		reducedText = []

		#Fill in code here
		# Initialize Porter Stemmer
		stemmer = PorterStemmer()

		# Use Porter stemmer to stem tokens
		for token_list in text:
			stemmed_tokens = [stemmer.stem(token) for token in token_list]
			reducedText.append(stemmed_tokens)
		
		return reducedText


