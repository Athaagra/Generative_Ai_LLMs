import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
text = """Contrary to popular belief, Lorem Ipsum is not simply random text. It has roots in a piece of classical Latin literature from 45 BC, making it over 2000 years old. Richard McClintock, a Latin professor at Hampden-Sydney College in Virginia, looked up one of the more obscure Latin words, consectetur, from a Lorem Ipsum passage, and going through the cites of the word in classical literature, discovered the undoubtable source. Lorem Ipsum comes from sections 1.10.32 and 1.10.33 of "de Finibus Bonorum et Malorum" (The Extremes of Good and Evil) by Cicero, written in 45 BC. This book is a treatise on the theory of ethics, very popular during the Renaissance. The first line of Lorem Ipsum, "Lorem ipsum dolor sit amet..", comes from a line in section 1.10.32.

The standard chunk of Lorem Ipsum used since 1966 is reproduced below for those interested. Sections 1.10.32 and 1.10.33 from "de Finibus Bonorum et Malorum" by Cicero are also reproduced in their exact original form, accompanied by English versions from the 1914 translation by H. Rackham."""
tokenizer = Tokenizer()
tokenizer.fit_on_texts([text])
len(tokenizer.word_index)
for sentence in text.split('\n'):
	print(tokenizer.texts_to_sequences([sentence])[0])

input_sequences = []

for sentence in text.split('\n'):
	tokenized_sentence = tokenizer.texts_to_sequences([sentence])[0]
	for i in range(1, len(tokenized_sentence)):
	 input_sequences.append(tokenized_sentence[:i+1])

input_sequences
max_len=max([len(x) for x in input_sequences])

from tensorflow.keras.preprocessing.sequence import pad_sequences
padded_input_sequences=pad_sequences(input_sequences, maxlen=max_len, padding='pre')

padded_input_sequences
X = padded_input_sequences[:,:-1]
y = padded_input_sequences[:,-1]
X
y
numcl = len(y)
tokenizer.word_index
from tensorflow.keras.utils import to_categorical
yn = to_categorical(y, num_classes=len(y))
y.shape
X.shape
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense

model = Sequential()
model.add(Embedding(len(y),100,input_length=135))
model.add(LSTM(150))
model.add(Dense(len(y),activation='softmax'))
model.compile(loss='categorical_crossentropy',optimizer='adam',metrics=['accuracy'])
model.summary()
print(X.shape)
print(yn.shape)
print(numcl)
model.fit(X,yn,epochs=100)

text2 = "Contrary"
#tokenization
token_text = tokenizer.texts_to_sequences([text2])[0]
#padding 
padded_text = pad_sequences([token_text], maxlen=135,padding='pre')
#model prediction
model.predict(padded_text)

import numpy as np
pos = np.argmax(model.predict(padded_text))
tokenizer.word_index
for word, index in tokenizer.word_index.items():
    if index==pos:
        print(word)
