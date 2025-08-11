from util import *

# Add your import statements here
from nltk.tokenize import TreebankWordTokenizer
import re


class Tokenization():

	def naive(self, text):
		"""
		Tokenization using a Naive Approach

		Parameters
		----------
		arg1 : list
			A list of strings where each string is a single sentence

		Returns
		-------
		list
			A list of lists where each sub-list is a sequence of tokens
		"""

		tokenizedText = []

		#Fill in code here

		# Regular Expression for matching tokens
		regex = r"[\w]+|[.,;?!]"

		# Loop through the string list and create and add token list to tokenizedText
		for string in text:
			tokens = re.findall(regex, string)
			tokenizedText.append(tokens)

		return tokenizedText



	def pennTreeBank(self, text):
		"""
		Tokenization using the Penn Tree Bank Tokenizer

		Parameters
		----------
		arg1 : list
			A list of strings where each string is a single sentence

		Returns
		-------
		list
			A list of lists where each sub-list is a sequence of tokens
		"""

		tokenizedText = []

		#Fill in code here
		tokenizer = TreebankWordTokenizer()

		for string in text:
			tokens = tokenizer.tokenize(string)
			tokenizedText.append(tokens)

		return tokenizedText
	