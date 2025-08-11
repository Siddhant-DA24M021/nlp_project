import json
import random
import string
from typing import List, Dict, Set
from collections import Counter
from spelling_checker import SpellChecker
from edit_distance import EditDistance
from tqdm import tqdm

def load_json_file(filename: str) -> List[Dict]:
    """Load data from a JSON file."""
    with open(filename, 'r', encoding='utf-8') as f:
        return json.load(f)

def extract_words_from_text(text: str) -> List[str]:
    """Extract individual words from text, removing punctuation and converting to lowercase."""
    # Remove punctuation and convert to lowercase
    text = text.lower()
    # Replace punctuation with spaces
    for punct in string.punctuation:
        text = text.replace(punct, ' ')
    # Split by whitespace and filter out empty strings
    words = [word for word in text.split() if word]
    return words

def build_vocabulary(documents: List[Dict]) -> Set[str]:
    """Build vocabulary from documents."""
    vocabulary = set()
    for doc in documents:
        # Extract words from body
        if 'body' in doc:
            vocabulary.update(extract_words_from_text(doc['body']))
    return vocabulary

def extract_query_words(queries: List[Dict]) -> Set[str]:
    """Extract words from queries."""
    query_words = set()
    for query_item in queries:
        if 'query' in query_item:
            query_words.update(extract_words_from_text(query_item['query']))
    return query_words

def introduce_spelling_errors(word: str, error_type: str = None) -> str:
    """Introduce spelling errors into a word."""
    if len(word) <= 2:
        return word  # Don't modify very short words
    
    if error_type is None:
        # Randomly choose an error type
        error_type = random.choice(['insert', 'delete', 'substitute', 'transpose'])
    
    if error_type == 'insert':
        # Insert a random character
        pos = random.randint(0, len(word))
        char = random.choice(string.ascii_lowercase)
        return word[:pos] + char + word[pos:]
    
    elif error_type == 'delete':
        # Delete a random character
        pos = random.randint(0, len(word) - 1)
        return word[:pos] + word[pos + 1:]
    
    elif error_type == 'substitute':
        # Substitute a random character
        pos = random.randint(0, len(word) - 1)
        char = random.choice(string.ascii_lowercase.replace(word[pos], ''))
        return word[:pos] + char + word[pos + 1:]
    
    elif error_type == 'transpose':
        # Transpose two adjacent characters
        if len(word) <= 1:
            return word
        pos = random.randint(0, len(word) - 2)
        return word[:pos] + word[pos + 1] + word[pos] + word[pos + 2:]
    
    return word

def evaluate_spell_checker():
    """Main function to evaluate the spelling checker."""
    # 1. Load documents and queries
    doc_folder_path = "cranfield\cran_docs.json"
    query_folder_path = "cranfield\cran_queries.json"
    documents = load_json_file(doc_folder_path)
    queries = load_json_file(query_folder_path)

    # 2. Build vocabulary from documents
    vocab = build_vocabulary(documents)
    
    # 3. Get words from queries for testing
    query_words = extract_query_words(queries)
    test_words = list(query_words)
    
    # 4. Create test pairs: (original_word, misspelled_word)
    test_pairs = []
    for word in test_words:
        if len(word) > 2:  # Only modify words longer than 2 characters
            misspelled = introduce_spelling_errors(word)
            test_pairs.append((word, misspelled))
        
    # 5. Create SpellChecker
    edit_distance = EditDistance(insert_cost=1.0, delete_cost=1.0, substitute_cost=1.0)
    spell_checker = SpellChecker(list(vocab), edit_distance)
        

    # 6. Evaluate performance
    exact_matches = 0
    in_top5 = 0
    total = len(test_pairs)
    
    # Store some sample corrections for display
    sample_corrections = []
    
    for original, misspelled in tqdm(test_pairs):
        # Get correction and candidates
        correction = spell_checker.correct(misspelled)
        candidates = spell_checker.get_candidates(misspelled)
        
        # Check if correction matches original
        if correction == original:
            exact_matches += 1
        
        # Check if original is in top 5 candidates
        if original in candidates:
            in_top5 += 1
        
        # Store sample for display (first 10)
        if len(sample_corrections) < 10:
            sample_corrections.append({
                "original": original,
                "misspelled": misspelled,
                "correction": correction,
                "candidates": candidates
            })
    
    # 7. Calculate accuracy
    exact_match_accuracy = exact_matches / total * 100 if total > 0 else 0
    top5_accuracy = in_top5 / total * 100 if total > 0 else 0
    
    # 8. Display results
    print("\n=== RESULTS ===")
    print(f"Exact match accuracy: {exact_match_accuracy:.2f}%")
    print(f"Top-5 accuracy: {top5_accuracy:.2f}%")
    
    print("\nSample corrections:")
    for i, sample in enumerate(sample_corrections):
        success = "S" if sample["correction"] == sample["original"] else "F"
        print(f"{i+1}. {success} Original: '{sample['original']}', Misspelled: '{sample['misspelled']}', Correction: '{sample['correction']}'")
        print(f"   Candidates: {sample['candidates']}")
    
    return {
        "exact_match_accuracy": exact_match_accuracy,
        "top5_accuracy": top5_accuracy,
        "sample_corrections": sample_corrections
    }

if __name__ == "__main__":   
    # Run evaluation
    evaluate_spell_checker()