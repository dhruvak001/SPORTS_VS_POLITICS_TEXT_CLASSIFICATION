"""
Text Preprocessing Module
Handles cleaning, tokenization, and normalization of text data
"""

import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer, PorterStemmer
import pandas as pd
import numpy as np
from typing import List, Union
from tqdm import tqdm


class TextPreprocessor:
    """
    Comprehensive text preprocessing pipeline
    """
    
    def __init__(self, 
                 lowercase: bool = True,
                 remove_punctuation: bool = True,
                 remove_numbers: bool = False,
                 remove_stopwords: bool = False,
                 lemmatize: bool = True,
                 stem: bool = False,
                 min_word_length: int = 2,
                 max_word_length: int = 20):
        """
        Initialize preprocessor with configuration
        
        Args:
            lowercase: Convert text to lowercase
            remove_punctuation: Remove punctuation marks
            remove_numbers: Remove numeric characters
            remove_stopwords: Remove common stopwords
            lemmatize: Apply lemmatization
            stem: Apply stemming (mutually exclusive with lemmatize)
            min_word_length: Minimum word length to keep
            max_word_length: Maximum word length to keep
        """
        self.lowercase = lowercase
        self.remove_punctuation = remove_punctuation
        self.remove_numbers = remove_numbers
        self.remove_stopwords = remove_stopwords
        self.lemmatize = lemmatize
        self.stem = stem
        self.min_word_length = min_word_length
        self.max_word_length = max_word_length
        
        # Download required NLTK data
        self._download_nltk_data()
        
        # Initialize tools
        if self.remove_stopwords:
            self.stop_words = set(stopwords.words('english'))
        
        if self.lemmatize:
            self.lemmatizer = WordNetLemmatizer()
        
        if self.stem:
            self.stemmer = PorterStemmer()
    
    def _download_nltk_data(self):
        """Download required NLTK data packages"""
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            try:
                nltk.download('punkt', quiet=True)
            except:
                pass
        
        try:
            nltk.data.find('corpora/stopwords')
        except LookupError:
            try:
                nltk.download('stopwords', quiet=True)
            except:
                pass
        
        try:
            nltk.data.find('corpora/wordnet')
        except LookupError:
            try:
                nltk.download('wordnet', quiet=True)
            except:
                pass
        
        try:
            nltk.data.find('corpora/omw-1.4')
        except LookupError:
            try:
                nltk.download('omw-1.4', quiet=True)
            except:
                pass
    
    def clean_text(self, text: str) -> str:
        """
        Clean individual text document
        
        Args:
            text: Input text string
            
        Returns:
            Cleaned text string
        """
        if not isinstance(text, str):
            return ""
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove HTML tags
        text = re.sub(r'<.*?>', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def preprocess_text(self, text: str) -> str:
        """
        Apply full preprocessing pipeline to text
        
        Args:
            text: Input text string
            
        Returns:
            Preprocessed text string
        """
        # Clean text
        text = self.clean_text(text)
        
        # Lowercase
        if self.lowercase:
            text = text.lower()
        
        # Remove numbers
        if self.remove_numbers:
            text = re.sub(r'\d+', '', text)
        
        # Remove punctuation
        if self.remove_punctuation:
            text = text.translate(str.maketrans('', '', string.punctuation))
        
        # Tokenize
        try:
            tokens = word_tokenize(text)
        except:
            # Fallback to simple split if word_tokenize fails
            tokens = text.split()
        
        # Filter by word length
        tokens = [t for t in tokens if self.min_word_length <= len(t) <= self.max_word_length]
        
        # Remove stopwords
        if self.remove_stopwords:
            tokens = [t for t in tokens if t not in self.stop_words]
        
        # Lemmatize
        if self.lemmatize and not self.stem:
            try:
                tokens = [self.lemmatizer.lemmatize(t) for t in tokens]
            except:
                pass  # Skip lemmatization if it fails
        
        # Stem
        if self.stem and not self.lemmatize:
            try:
                tokens = [self.stemmer.stem(t) for t in tokens]
            except:
                pass  # Skip stemming if it fails
        
        # Join tokens back into text
        processed_text = ' '.join(tokens)
        
        return processed_text
    
    def preprocess_corpus(self, texts: Union[List[str], pd.Series], 
                         show_progress: bool = True) -> List[str]:
        """
        Preprocess a corpus of texts
        
        Args:
            texts: List or Series of text strings
            show_progress: Show progress bar
            
        Returns:
            List of preprocessed texts
        """
        if isinstance(texts, pd.Series):
            texts = texts.tolist()
        
        if show_progress:
            return [self.preprocess_text(text) for text in tqdm(texts, desc="Preprocessing")]
        else:
            return [self.preprocess_text(text) for text in texts]
    
    def get_vocabulary(self, texts: List[str]) -> set:
        """
        Extract vocabulary from preprocessed texts
        
        Args:
            texts: List of preprocessed texts
            
        Returns:
            Set of unique words
        """
        vocab = set()
        for text in texts:
            vocab.update(text.split())
        return vocab
    
    def get_word_frequencies(self, texts: List[str]) -> dict:
        """
        Calculate word frequencies across corpus
        
        Args:
            texts: List of preprocessed texts
            
        Returns:
            Dictionary mapping words to frequencies
        """
        word_freq = {}
        for text in texts:
            for word in text.split():
                word_freq[word] = word_freq.get(word, 0) + 1
        return word_freq


def compare_preprocessing_strategies(text_sample: str):
    """
    Compare different preprocessing strategies on sample text
    
    Args:
        text_sample: Sample text to demonstrate preprocessing
    """
    print("Original Text:")
    print(text_sample)
    print("\n" + "="*80 + "\n")
    
    strategies = [
        {
            'name': 'Minimal (lowercase only)',
            'config': {'lowercase': True, 'remove_punctuation': False, 
                      'remove_stopwords': False, 'lemmatize': False}
        },
        {
            'name': 'Standard (lowercase + punctuation)',
            'config': {'lowercase': True, 'remove_punctuation': True,
                      'remove_stopwords': False, 'lemmatize': False}
        },
        {
            'name': 'With Stopwords Removal',
            'config': {'lowercase': True, 'remove_punctuation': True,
                      'remove_stopwords': True, 'lemmatize': False}
        },
        {
            'name': 'With Lemmatization',
            'config': {'lowercase': True, 'remove_punctuation': True,
                      'remove_stopwords': False, 'lemmatize': True}
        },
        {
            'name': 'Full Pipeline',
            'config': {'lowercase': True, 'remove_punctuation': True,
                      'remove_stopwords': True, 'lemmatize': True}
        }
    ]
    
    for strategy in strategies:
        preprocessor = TextPreprocessor(**strategy['config'])
        processed = preprocessor.preprocess_text(text_sample)
        print(f"{strategy['name']}:")
        print(processed)
        print(f"Word count: {len(processed.split())}")
        print("\n" + "-"*80 + "\n")


if __name__ == "__main__":
    # Test preprocessing
    sample_text = """
    The basketball team won the championship game with a score of 95-87. 
    The players celebrated their victory at the stadium with thousands of fans!
    Visit our website at http://example.com for more sports news.
    """
    
    print("Testing Text Preprocessing\n")
    compare_preprocessing_strategies(sample_text)
