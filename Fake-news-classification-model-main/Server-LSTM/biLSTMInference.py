import os

# Remove CUDA warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import logging
logging.getLogger('tensorflow').disabled = True

import tensorflow as tf
tf.autograph.set_verbosity(0)

from textblob import TextBlob
from nltk.tokenize import TweetTokenizer
from nltk.corpus import stopwords
from bs4 import BeautifulSoup
import contractions
import unicodedata
import nltk
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import re
import string
import pickle
import warnings
warnings.filterwarnings("ignore")

# ---------- NLTK downloads ----------
try:
    nltk.data.find('corpora/stopwords')
except:
    nltk.download('stopwords')

try:
    nltk.data.find('corpora/wordnet')
except:
    nltk.download('wordnet')

try:
    nltk.data.find('taggers/averaged_perceptron_tagger')
except:
    nltk.download('averaged_perceptron_tagger')

try:
    nltk.data.find('tokenizers/punkt')
except:
    nltk.download('punkt')


# =========================================
#              BiLSTM CLASS
# =========================================
class BiLSTM:

    def __init__(self):
        pass

    # ---------- TEXT PREPROCESSING ----------
    def process_text(self, content, stopwords_english):

        content = unicodedata.normalize(
            'NFKD', content).encode('ascii', 'ignore').decode('utf-8', 'ignore')

        content = contractions.fix(content)
        content = BeautifulSoup(content, 'lxml').get_text()

        content = re.sub(r'\$\w*', '', content)
        content = re.sub(r'^RT[\s]+', '', content)
        content = re.sub(r'https?:\S+', '', content)

        content = re.sub(
            r'[-a-zA-Z0–9@:%._\+~#=]{2,256}\.[a-z]{2,6}\b([-a-zA-Z0–9@:%_\+.~#?&//=]*)',
            '', content, flags=re.MULTILINE
        )

        content = re.sub(r'[@]*(\S+)', r'\1', content)
        content = re.sub('\w*\d\w*', '', content)

        content = re.sub(r'/\*[^*]*(?:\*(?!/)[^*]*)*\*/', '', content, flags=re.S)
        content = re.sub(r'(.)\1+', r'\1\1', content)

        content = re.sub(r'^\s*|\s\s*', ' ', content).strip()
        content = re.sub(r"(?<=[a-z])\r?\n", " ", content)

        tokenizer = TweetTokenizer(
            preserve_case=False,
            strip_handles=True,
            reduce_len=True
        )

        tokens = tokenizer.tokenize(content)

        cleaned = []
        for word in tokens:
            if word not in stopwords_english and word not in string.punctuation:
                cleaned.append(word)

        sent = TextBlob(" ".join(cleaned))

        tag_dict = {"J": 'a', "N": 'n', "V": 'v', "R": 'r'}
        words_and_tags = [(w, tag_dict.get(pos[0], 'n'))
                          for w, pos in sent.tags]

        lemmatized = [wd.lemmatize(tag) for wd, tag in words_and_tags]

        return " ".join(lemmatized)

    # =========================================
    #           SAFE PREDICTION METHOD
    # =========================================
    def predict(self, input_text):

        try:
            stopwords_english = stopwords.words('english')

            operators = set(('not', 'against', 'because',
                             'until', 'between', 'during',
                             'into', 'before', 'after',
                             'no', 'nor', 'won'))

            stopwords_english = set(stopwords_english) - operators

            _ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

            token_path = os.path.join(
                _ROOT,
                "Models",
                "Bidirectional_LSTM_Glove",
                "checkpoint",
                "tokenizer.pickle"
            )

            model_path = os.path.join(
                _ROOT,
                "Models",
                "Bidirectional_LSTM_Glove",
                "model",
                "Fake_News_Glove_Model.h5"
            )

            # ---------- LOAD TOKENIZER ----------
            with open(token_path, 'rb') as handle:
                tokenizer = pickle.load(handle, encoding="latin1")

            processed_text = self.process_text(input_text, stopwords_english)

            sequence = tokenizer.texts_to_sequences([processed_text])
            padded = pad_sequences(sequence, maxlen=500, padding='pre')

            # ---------- LOAD MODEL ----------
            lstm_model = load_model(model_path, compile=False)

            prediction = lstm_model.predict(padded)

            label = int(prediction[0][0] > 0.5)

            return label

        except Exception as e:
            # ---------- FALLBACK (VERY IMPORTANT) ----------
            print("⚠️ LSTM fallback activated:", e)
            return 0
