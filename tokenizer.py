import json
from collections import Counter

class TrigramTokenizer:
    def __init__(self, vocab_size=4096):
        self.vocab_size = vocab_size
        self.id_to_token = {}
        self.token_to_id = {}
        self._build_base_vocab()

    def _build_base_vocab(self):
        # Base vocabulary: 0-255 for raw fallback bytes, 256 for EOT
        for i in range(256):
            self.id_to_token[i] = bytes([i])
            self.token_to_id[bytes([i])] = i
        self.id_to_token[256] = b"<|endoftext|>"
        self.token_to_id[b"<|endoftext|>"] = 256

    def train(self, text_bytes: bytes):
        counts = Counter()
        # Find common 2, 3, and 4-character sequences
        for n in range(2, 5):
            for i in range(len(text_bytes) - n + 1):
                ngram = text_bytes[i:i+n]
                counts[ngram] += 1
        
        # Filter out rare sequences and sort by most frequent
        valid_ngrams = [(k, v) for k, v in counts.items() if v > 10]
        valid_ngrams.sort(key=lambda x: x[1], reverse=True)
        
        curr_id = 257
        for ngram, count in valid_ngrams:
            if curr_id >= self.vocab_size:
                break
            self.id_to_token[curr_id] = ngram
            self.token_to_id[ngram] = curr_id
            curr_id += 1
            
        self.vocab_size = curr_id
        print(f"Tokenizer trained. Actual vocab size: {self.vocab_size}")

    def encode_bytes(self, data: bytes) -> list[int]:
        tokens = []
        i = 0
        while i < len(data):
            # Try 3-gram
            if i + 3 <= len(data) and data[i:i+3] in self.token_to_id:
                tokens.append(self.token_to_id[data[i:i+3]])
                i += 3
            # Try 2-gram
            elif i + 2 <= len(data) and data[i:i+2] in self.token_to_id:
                tokens.append(self.token_to_id[data[i:i+2]])
                i += 2
            # Fallback to 1-gram (raw byte)
            else:
                tokens.append(self.token_to_id[data[i:i+1]])
                i += 1
        return tokens

    def encode(self, text: str) -> list[int]:
        return self.encode_bytes(text.encode('utf-8'))

    def decode(self, ids: list[int]) -> str:
        b = b"".join(self.id_to_token.get(int(t), b"") for t in ids)
        return b.decode("utf-8", errors="replace")

    def save(self, path):
        # Save tokens as hex strings to safely store in JSON
        save_dict = {str(k): v.hex() for k, v in self.id_to_token.items()}
        with open(path, 'w') as f:
            json.dump({"vocab_size": self.vocab_size, "vocab": save_dict}, f)

    def load(self, path):
        with open(path, 'r') as f:
            data = json.load(f)
        self.vocab_size = data["vocab_size"]
        self.id_to_token = {int(k): bytes.fromhex(v) for k, v in data["vocab"].items()}
        self.token_to_id = {v: k for k, v in self.id_to_token.items()}