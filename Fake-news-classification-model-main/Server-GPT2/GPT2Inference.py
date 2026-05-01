import torch
from transformers import GPT2Tokenizer, GPT2ForSequenceClassification

class GPT2:
    def __init__(self):
        # Device selection
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print("Device:", self.device)

        # Load pretrained GPT2 tokenizer
        self.tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

        # Load GPT2 model for binary classification
        self.model = GPT2ForSequenceClassification.from_pretrained(
            "gpt2",
            num_labels=2
        )

        self.model.to(self.device)
        self.model.eval()

    def predict(self, text):
        # GPT2 max token limit
        text = text[:1024]

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)

        logits = outputs.logits
        prediction = torch.argmax(logits, dim=-1).item()
        return prediction
