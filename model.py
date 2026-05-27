import nltk
from nltk.corpus import brown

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