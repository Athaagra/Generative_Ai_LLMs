import tensorflow as tf
#from keras.backend.tensorflow_backend import set_session
from tensorflow.keras import backend as K
#config = tf.ConfigProto()
#config.gpu_options.allow_growth = True
#config.log_device_placement = True 
#sess = tf.Session(config=config)
#set_session(sess)
gpus = tf.config.list_physical_devices('GPU')
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

from keras.models import Sequential, Model
#from keras.layers.embeddings import Embedding
from tensorflow.keras.layers import Embedding

#from keras.layers import Input, Activation, Dense, CuDNNLSTM, Permute, Dropout, BatchNormalization, add, dot, concatenate
from keras.layers import Input, Activation, Dense, LSTM, Permute, Dropout, BatchNormalization, add, dot, concatenate

#from keras.utils.data.utils import get_file
#from keras.preprocessing.sequence import pad_sequences
from keras.utils import get_file, pad_sequences
from keras.optimizers import Adam
from functools import reduce
import tarfile
import numpy as np
import re
import time

#def tokenize(sent):
#	return [x.strip() for x in re.split(r'(\W+)?', sent) if x.strip()]
def tokenize(sent):
    return [x.strip() for x in re.split(r'(\W+)', sent) if x and x.strip()]



#Parse stories provided in the bAbi tasks format
#If only supporting is true, only the sentences
#that support the answer are kept
def parse_stories(lines, only_supporting=False):
	data=[]
	story=[]
	for line in lines:
		line = line.decode('utf-8').strip()
		id, line = line.split(' ',1)
		id = int(id)
		if id == 1:
			story=[]
		if '\t' in line:
			q, a, supporting = line.split('\t')
			q = tokenize(q)
			substory = None
			if only_supporting:
				# Only select the related substory
				supporting = map(int, supporting.split())
				substory = [story[i - 1] for i in supporting]
			else:
				#Provide all the substories
				substory = [x for x in story if x]
			data.append((substory, q, a))
			story.append('')
		else:
			sent = tokenize(line)
			story.append(sent)
	return data

#Given a file, read the file, retrieve the stories,
#and then convert the sentences into a single story.
#if max_length is supplied, any stories longer than max_length tokens will be discarded.
def get_stories(file, only_supporting=False,max_length=None):
	data = parse_stories(file.readlines(), only_supporting=only_supporting)
	flat = lambda data: reduce(lambda i, j: i + j,data)
	data = [(flat(story), question, answer) for story, question, answer in data if not max_length or len(flat(story)) < max_length]
	return data

def vectorize_stories(data, word_id, story_maxlen, question_maxlen):
	X = []
	Q = []
	Y = []
	for story, question, answer in data:
		x = [word_id[i] for i in story]
		q = [word_id[i] for i in question]
		# Index 0 is reserved
		y = np.zeros(len(word_id) + 1)
		y[word_id[answer]]=1
		X.append(x)
		Q.append(q)
		Y.append(y)
	return (pad_sequences(X, maxlen=story_maxlen), pad_sequences(Q, maxlen=question_maxlen),np.array(Y))

#tar_file = tarfile.open(get_file('babi-tasks-v1-2.tar.gz',origin='https://s3.amazonaws.com/text-datasets/babi_tasks-20_v1-2.tar.gz'))
#path = get_file(
#    'babi-tasks-v1-2.tar.gz',
#    origin='https://githubusercontent.com',
#)
#tar_file = tarfile.open(path)
# Run once in terminal: pip install datasets
### Option 1
from datasets import load_dataset

tar_file = load_dataset("Muennighoff/babi")
#import os
#import tarfile
#import urllib.request
### Option 2
#filename = "tasks_1-20_v1-2.tar.gz"
#url = "https://github.com"

#if not os.path.exists(filename):
#    urllib.request.urlretrieve(url, filename)

#tar_file = tarfile.open(filename)

challenges = {	'single_supporting_fact_10k':'tasks_1-20_v1-2/en-10k/qa1_single-supporting-fact_{}.txt',
'single_supporting_facts_10k':'tasks_1-20_v1-2/en-10k/qa2_two-supporting-fact_{}.txt',
}
challenge_type = 'single_supporting_fact_10k'
challenge = challenges[challenge_type]
print(tar_file)
ds = tar_file
#train_stories = get_stories(tar_file.extractfile(challenge.format('train')))
#test_stories = get_stories(tar_file.extractfile(challenge.format('test')))
def hf_to_stories(split, task_id=1):
    stories = []
    for row in split:
        if row["task"] == task_id:
            story = tokenize(row["passage"])
            query = tokenize(row["question"])
            answer = row["answer"]
            stories.append((story, query, answer))
    return stories

train_stories = hf_to_stories(ds["train"], task_id=1)
test_stories = hf_to_stories(ds["test"], task_id=1)
print('Train stories length:',len(train_stories))
print('Test stories length:',len(test_stories))

train_stories[899]
test_stories[1]

vocab = set()
for story, question, answer in train_stories + test_stories:
  vocab |= set(story + question + [answer])
vocab = sorted(vocab)
print(vocab)
# Reserver 0 for masking via pad_sequences
vocab_size = len(vocab) + 1
vocab_size 

story_maxlen = max(map(len, (s for s, _, _ in train_stories + test_stories)))
question_maxlen = max(map(len, (s for _, s,_ in train_stories + test_stories)))

print('Story max length:', story_maxlen)
print('Question max length:', question_maxlen)

word2id = dict((w,i+1) for i,w in enumerate(vocab))
print(word2id)

inputs_train, questions_train, answers_train = vectorize_stories(train_stories, word2id, story_maxlen, question_maxlen)
inputs_test, questions_test, answers_test = vectorize_stories(test_stories, word2id, story_maxlen, question_maxlen)
 
print('inputs train shape:',inputs_train.shape)
print('inputs test shape:',inputs_test.shape)
print('queries train shape:',questions_train.shape)
print('queries test shape:',questions_test.shape)
print('answers train shape:',answers_train.shape)
print('answers test shape:',answers_test.shape)

story_sequence = Input((story_maxlen,))
question = Input((question_maxlen,))

#embed the input sequence into a sequence of vectors for the stories 
input_encoder_s= Sequential()
input_encoder_s.add(Embedding(input_dim=vocab_size,output_dim=64))
input_encoder_s.add(Dropout(0.3))

#embed the input sequence into a sequence of vectors for the stories 
input_encoder_q= Sequential()
input_encoder_q.add(Embedding(input_dim=vocab_size,output_dim=question_maxlen))
input_encoder_q.add(Dropout(0.3))

#embed the input sequence into a sequence of vectors for the stories 
question_encoder= Sequential()
question_encoder.add(Embedding(input_dim=vocab_size,output_dim=64, input_length=question_maxlen))
question_encoder.add(Dropout(0.3))

#embed the input sequence into a sequence of vectors for the stories 
input_encoded_s= input_encoder_s(story_sequence)
input_encoded_q= input_encoder_q(story_sequence)
question_encoded= question_encoder(question)

#comput a 'match' between the firt input vector_sequence
# and the question vector sequence 
# shape: '(samle, story_maxlen, question_maxlen)'
match = dot([input_encoded_s, question_encoded], axes=(2, 2))
match = Activation('softmax')(match)
#add the match matrix with the second input vector sequence
response = add([match, input_encoded_q]) # (samples, story_maxlen, question_maxlen)
response = Permute((2,1))(response) # (samples, question_maxlen, story_maxlen)
# concatenate the match matrix with the question vector sequence 
answer = concatenate([response, question_encoded])
#answer = CuDNNLSTM(32)(answer)
answer = LSTM(32)(answer)
answer = Dropout(0.3)(answer)
answer = BatchNormalization()(answer)
output =  Dense(vocab_size)(answer) #(samples, vocab_size)
output = Activation('softmax')(output)
model = Model([story_sequence, question],output)
model.summary()
model.compile(optimizer=Adam(0.005),loss='categorical_crossentropy', metrics=['accuracy'])
start_time = time.time()
model.fit([inputs_train, questions_train], answers_train,
			batch_size=128,
			epochs=120,
			validation_data=([inputs_test,questions_test], answers_test))
model.save('../data/chatbot/chatbot_model.h5')
model.load_weights('../data/chatbot/chatbot_model.h5')
pred = model.predict(([inputs_test,questions_test]))
print(f"Elapsed time: {time.time() - start_time:.2f}s")
n=np.random.randint(0,1000)
story_list = test_stories[n][0]
story =''.join(word for word in story_list)
print("Story is:",story)
question_list = test_stories[n][1]
question =''.join(word for word in question_list)
print("Question is:",question)

answer = test_stories[n][2]
print("Actual answer is:",answer)
pred[n]
max_value = np.argmax(pred[n])
max_value

for key, val in word2id.items():
	if val == max_value:
		k = key
print("Machine answer is: ", k)
print("Machine say: I am ", pred[n][max_value],"certain of it")
