from edit_distance import EditDistance
import numpy as np
from typing import List


class SpellChecker:
    """
    A spell checker that suggests corrections for misspelled words
    based on a vocabulary and edit distance calculations.
    """
    
    def __init__(self, vocabulary: List[str], edit_distance: EditDistance = None):
        """
        Initialize the spell checker with a vocabulary.
        
        Args:
            vocabulary: List of correctly spelled words
            edit_distance: EditDistance object to use (default: EditDistance with default costs)
        """
        self.vocabulary = [word.lower() for word in vocabulary]  # Normalize to lowercase
        self.edit_distance = edit_distance or EditDistance()
    
    def get_candidates(self, word: str, top_n: int = 5) -> List[str]:
        """
        Find the top N closest words in the vocabulary based on edit distance.
        
        Args:
            word: The potentially misspelled word
            top_n: Number of suggestions to return
            
        Returns:
            List of the top N closest words
        """
        word = word.lower()
        
        # If the word is already in vocabulary, return it
        if word in self.vocabulary:
            return [word]
        
        # Calculate edit distance for each word in vocabulary
        candidates = []
        for vocab_word in self.vocabulary:
            distance = self.edit_distance.calculate(word, vocab_word)
            candidates.append((vocab_word, distance))
        
        # Sort by distance (ascending)
        candidates.sort(key=lambda x: x[1])
        
        # Return the top N words
        return [candidate[0] for candidate in candidates[:top_n]]
    
    def correct(self, word: str, temperature: float = 0.5) -> str:
        """
        Suggest a correction for a word using softmax over edit distances.
        
        Args:
            word: The potentially misspelled word
            temperature: Controls randomness (lower = more deterministic)
            
        Returns:
            The selected correction
        """
        word = word.lower()
        
        # If the word is already in vocabulary, return it
        if word in self.vocabulary:
            return word
        
        # Get top 5 candidates with their distances
        candidates = []
        for vocab_word in self.vocabulary:
            distance = self.edit_distance.calculate(word, vocab_word)
            candidates.append((vocab_word, distance))
        
        # Sort by distance (ascending)
        candidates.sort(key=lambda x: x[1])
        top_candidates = candidates[:5]
        
        # Convert distances to scores (lower distance = higher score)
        # Use negative distances for the softmax (so smaller distances get higher probabilities)
        distances = np.array([-candidate[1] for candidate in top_candidates])
        
        # Apply temperature scaling
        scaled_distances = distances / temperature
        
        # Calculate softmax probabilities
        exp_distances = np.exp(scaled_distances - np.max(scaled_distances))  # Subtract max for numerical stability
        probabilities = exp_distances / np.sum(exp_distances)
        
        # Sample from the distribution
        selected_index = np.random.choice(len(top_candidates), p=probabilities)
        
        return top_candidates[selected_index][0]  