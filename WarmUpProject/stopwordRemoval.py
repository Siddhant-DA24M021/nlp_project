from util import *

# Add your import statements here
import nltk
from nltk.corpus import stopwords

try:
	nltk.data.find("stopwords")
except LookupError:
	nltk.download("stopwords")


class StopwordRemoval():

	def fromList(self, text):
		"""
		Sentence Segmentation using the Punkt Tokenizer

		Parameters
		----------
		arg1 : list
			A list of lists where each sub-list is a sequence of tokens
			representing a sentence

		Returns
		-------
		list
			A list of lists where each sub-list is a sequence of tokens
			representing a sentence with stopwords removed
		"""

		stopwordRemovedText = None

		#Fill in code here
		english_stopwords = set(stopwords.words("english"))
		stopwordRemovedText = [[word for word in token_list if word.lower() not in english_stopwords] for token_list in text]
		return stopwordRemovedText