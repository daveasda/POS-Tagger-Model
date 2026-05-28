import nltk
from nltk.corpus import brown
from nltk.tag import UnigramTagger
from nltk.tag import BigramTagger
import torch
from torch.utils.data import Dataset, DataLoader

nltk.download("brown")
nltk.download("universal_tagset")

tagged_sentences = brown.tagged_sents(tagset="universal")

# PASS 1: collect unique words and tags
unique_words = set()
unique_tags = set()

for sentence in tagged_sentences:
    for word, tag in sentence:
        unique_words.add(word)
        unique_tags.add(tag)

# PASS 2: build dictionaries once
word_to_id = {word: i for i, word in enumerate(sorted(unique_words))}
tag_to_id = {tag: i for i, tag in enumerate(sorted(unique_tags))}

# PASS 3: convert each sentence to IDs
all_word_ids = []
all_tag_ids = []

for sentence in tagged_sentences:
    sentence_word_ids = []
    sentence_tag_ids = []

    for word, tag in sentence:
        sentence_word_ids.append(word_to_id[word])
        sentence_tag_ids.append(tag_to_id[tag])

    all_word_ids.append(sentence_word_ids)
    all_tag_ids.append(sentence_tag_ids)

print(all_word_ids[0])
print(all_tag_ids[0])

training_data = tagged_sentences[:1000]

print(training_data[0])
print(len(training_data))

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"

word_set = {PAD_TOKEN, UNK_TOKEN}
tag_set = set()

for sentence in training_data:
    for word, tag in sentence:
        word_set.add(word.lower())
        tag_set.add(tag)

word_to_idx = {word: i for i, word in enumerate(sorted(word_set))}
tag_to_idx = {tag: i for i, tag in enumerate(sorted(tag_set))}
idx_to_tag = {i: tag for tag, i in tag_to_idx.items()}

print(len(word_to_idx))
print(len(tag_to_idx))
print(list(word_to_idx.items())[:10])
print(tag_to_idx)

class POSDataset(Dataset):
    def __init__(self, tagged_sentences,word_to_idx, tag_to_idx, window_size):
        self.tagged_sentences = tagged_sentences
        self.word_to_idx = word_to_idx
        self.tag_to_idx = tag_to_idx
        self.window_size = window_size
        self.half_window = window_size // 2

        self.examples = []
        self.build_examples()
    

    def build_examples(self):
        for sentence in self.tagged_sentences:
            words, tags = zip(*sentence)
            words = [word.lower() for word in words]

            padded_words = (
                [PAD_TOKEN] * self.half_window
                + list(words)
                + [PAD_TOKEN] * self.half_window
            )

            for i in range(len(words)):
                window_words = padded_words[i : i + self.window_size]

                window_ids = [
                    self.word_to_idx.get(word, self.word_to_idx[UNK_TOKEN])
                    for word in window_words
                ]

                tag = tags[i]
                tag_id = self.tag_to_idx[tag]

                self.examples.append((window_ids, tag_id))
                
dataset = POSDataset(training_data, word_to_idx, tag_to_idx, window_size=3)       