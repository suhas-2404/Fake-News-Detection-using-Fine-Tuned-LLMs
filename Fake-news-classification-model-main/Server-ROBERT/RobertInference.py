import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import logging
logging.getLogger('tensorflow').disabled = True

import tensorflow as tf
tf.autograph.set_verbosity(0)

import re
from simpletransformers.classification import ClassificationModel

class Robert:

    def __init__(self):

        # Load pretrained RoBERT model
        self.model = ClassificationModel(
            "roberta",
            "roberta-base",
            num_labels=2,
            use_cuda=False
        )

    def clean_txt(self, text):
        text = re.sub("'", "", text)
        text = re.sub("(\\W)+", " ", text)
        text = text.lower()
        return text

    def predict(self, text):

        sample = self.clean_txt(text)
        label, raw_outputs = self.model.predict([sample])
        return label[0]
