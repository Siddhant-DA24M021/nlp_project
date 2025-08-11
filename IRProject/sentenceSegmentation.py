from util import *

# Add your import statements here
from nltk.tokenize import PunktSentenceTokenizer




class SentenceSegmentation():

	def naive(self, text):
		"""
		Sentence Segmentation using a Naive Approach

		Parameters
		----------
		arg1 : str
			A string (a bunch of sentences)

		Returns
		-------
		list
			A list of strings where each string is a single sentence
		"""

		segmentedText = []

		#Fill in code here

		# Define punctuation marking which indicate end of sentence
		punctuations = ['.', '?', '!']

		sentence = ""

		# Loop over the text one character at a time
		for char in text:
			sentence += char

			# Add the sentence to segmentedText and clear sentence for the next sentence
			if char in punctuations:
				segmentedText.append(sentence)
				sentence = ""

		# Take care of any left over part of sentence that doesn't have punctuation
		if sentence:
			segmentedText.append(sentence)

		return segmentedText





	def punkt(self, text):
		"""
		Sentence Segmentation using the Punkt Tokenizer

		Parameters
		----------
		arg1 : str
			A string (a bunch of sentences)

		Returns
		-------
		list
			A list of strings where each strin is a single sentence
		"""

		segmentedText = None

		#Fill in code here
		tokenizer = PunktSentenceTokenizer()
		segmentedText = tokenizer.tokenize(text)

		
		return segmentedText
	