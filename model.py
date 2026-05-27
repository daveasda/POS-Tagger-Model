import nltk
from nltk.corpus import brown
nltk.download('brown')
nltk.download('universal_tagset')

# Load the Brown corpus with universal tagset
tagged_sentences = brown.tagged_sents(tagset='universal')

print(tagged_sentences[0])  # Print the first tagged sentence
print(f"Total number of tagged sentences: {len(tagged_sentences)}"  )

word_list = []
tag_list = []

unique_words = set(word_list)
unique_tags = set(tag_list)

for sentence in tagged_sentences:
    for word, tag in sentence:
        word_list.append(word)
        tag_list.append(tag)
        unique_words.add(word)
        unique_tags.add(tag)    

word_to_id = {word: i for i, word in enumerate(sorted(unique_words))}
tag_to_id = {tag: i for i, tag in enumerate(sorted(unique_tags))}


# Get the first 10 items as a list of tuples
first_10_items = list(word_to_id.items())[:10]

# Print them line by line
for key, value in first_10_items:
    print(f"{key}: {value}")

print(f"Total unique words: {len(unique_words)}")
print(f"Total unique tags: {len(unique_tags)}")
