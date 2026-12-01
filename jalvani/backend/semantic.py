import numpy as np

BASE = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'

class SemanticStance:
    def __init__(self, revision, classifier):
        self.revision = revision
        self.classifier = classifier

    def encode(self, texts):
        import torch
        from transformers import AutoTokenizer, AutoModel
        tokenizer = AutoTokenizer.from_pretrained(BASE, revision=self.revision, local_files_only=True)
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        encoder = AutoModel.from_pretrained(BASE, revision=self.revision, local_files_only=True).to(device).eval()
        vectors = []
        texts = list(texts)
        with torch.inference_mode():
            for i in range(0,len(texts),32):
                batch = tokenizer(texts[i:i+32],padding=True,truncation=True,max_length=128,return_tensors='pt').to(device)
                hidden = encoder(**batch).last_hidden_state
                mask = batch.attention_mask.unsqueeze(-1)
                pooled = (hidden * mask).sum(1) / mask.sum(1)
                vectors.append(torch.nn.functional.normalize(pooled).cpu().numpy())
        return np.concatenate(vectors)

    def predict(self, texts):
        return self.classifier.predict(self.encode(texts))

