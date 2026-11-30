"""Text preprocessing module for enterprise support ticket classification.

Handles tokenization, regex cleaning, lowercasing, normalization,
stop-word removal, and domain-specific token standardization.
"""

import re
import string
from typing import List, Union

# Domain-tailored stop words preserving key negations and ticket modal verbs
DEFAULT_STOP_WORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are",
    "as", "at", "be", "because", "been", "before", "being", "below", "between", "both", "but", "by",
    "could", "did", "do", "does", "doing", "down", "during", "each", "few", "for", "from",
    "further", "had", "has", "have", "having", "he", "her", "here", "hers", "herself", "him",
    "himself", "his", "how", "i", "if", "in", "into", "is", "it", "its", "itself", "just",
    "me", "more", "most", "my", "myself", "no", "nor", "of", "off", "on", "once", "only", "or",
    "other", "our", "ours", "ourselves", "out", "over", "own", "s", "same", "she", "should", "so",
    "some", "such", "t", "than", "that", "the", "their", "theirs", "them", "themselves", "then",
    "there", "these", "they", "this", "those", "through", "to", "too", "under", "until", "up",
    "very", "was", "we", "were", "what", "when", "where", "which", "while", "who", "whom", "why",
    "will", "with", "you", "your", "yours", "yourself", "yourselves"
}

# Regex patterns for normalization
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b")
HEX_ERROR_PATTERN = re.compile(r"\b0x[0-9a-fA-F]+\b")
ID_CODE_PATTERN = re.compile(r"\b[A-Z]{2,5}-\d+\b")
NUMBER_PATTERN = re.compile(r"\b\d+[\d,.]*\b")
MULTI_SPACE_PATTERN = re.compile(r"\s+")
# Punctuation to remove, preserving underscore for semantic tokens
PUNCT_CHARS = string.punctuation.replace("_", "")
PUNCT_TRANSLATION = str.maketrans(PUNCT_CHARS, " " * len(PUNCT_CHARS))

def clean_text(text: str, remove_stopwords: bool = True) -> str:
    """Preprocess, normalize, and sanitize raw support ticket text.
    
    Args:
        text: Raw text string (subject + body).
        remove_stopwords: Whether to filter out standard stop words.
        
    Returns:
        Cleaned, normalized text ready for TF-IDF vectorization.
    """
    if not text or not isinstance(text, str):
        return ""
    
    # Lowercase
    cleaned = text.lower()
    
    # Replace URLs and emails with semantic tokens
    cleaned = URL_PATTERN.sub(" url_token ", cleaned)
    cleaned = EMAIL_PATTERN.sub(" email_token ", cleaned)
    cleaned = HEX_ERROR_PATTERN.sub(" hex_code ", cleaned)
    cleaned = ID_CODE_PATTERN.sub(" id_token ", cleaned)
    
    # Remove punctuation by replacing with space
    cleaned = cleaned.translate(PUNCT_TRANSLATION)
    
    # Normalize numbers to a single token or remove
    cleaned = NUMBER_PATTERN.sub(" num_token ", cleaned)
    
    # Tokenize on whitespace
    tokens = cleaned.split()
    
    # Simple rule-based suffix normalization (lemmatization approximation without heavy nltk/spacy overhead)
    processed_tokens: List[str] = []
    for token in tokens:
        # Strip trailing 's', 'ing', 'ed', 'ly' for common word stems
        if len(token) > 4:
            if token.endswith("ing"):
                token = token[:-3]
            elif token.endswith("ed") and not token.endswith("eed"):
                token = token[:-2]
            elif token.endswith("ies") and len(token) > 5:
                token = token[:-3] + "y"
            elif token.endswith("s") and not token.endswith("ss"):
                token = token[:-1]
                
        if remove_stopwords and token in DEFAULT_STOP_WORDS:
            continue
            
        if len(token) > 1:
            processed_tokens.append(token)
            
    return " ".join(processed_tokens)


def batch_clean(texts: List[str]) -> List[str]:
    """Clean a batch of text documents."""
    return [clean_text(t) for t in texts]


class TicketTextPreprocessor:
    """Scikit-learn compatible transformer for text cleaning."""
    
    def __init__(self, remove_stopwords: bool = True):
        self.remove_stopwords = remove_stopwords
        
    def fit(self, X, y=None):
        return self
        
    def transform(self, X):
        return [clean_text(x, self.remove_stopwords) for x in X]
