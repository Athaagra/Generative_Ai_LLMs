import tensorflow as tf
from tensorflow.kera.preprocessing.text import Tokenizer

tokenizer = Tokenizer()
tokenizer.fit_on_texts([text])
len(tokenizer.word_index)
for sentence in text.split('\n'):
	print(tokenizer.texts_to_sequences([sentence]))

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
tokenizer.word_index
from tensorflow.keras.utils import to_categorical
to_categorical(y, num_classes=88)
y.shape
X.shape
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense

model = Sequential()
model.add(Embedding(88,100,input_lenght=33))
model.add(LSTM(150))
model.add(Dense(88,activation='softmax'))
model.compile(loss='categorical_crossentropy',optimizer='adam',metrics=['accuracy'])
model.summary()