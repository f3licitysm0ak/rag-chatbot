import ollama

EMBEDDING_MODEL = 'hf.co/CompendiumLabs/bge-base-en-v1.5-gguf'
LANGUAGE_MODEL = 'hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF'



vector_db = []

def add_chunk_to_database(chunk):
  embedding = ollama.embed(model=EMBEDDING_MODEL, input=chunk)["embeddings"][0]
  vector_db.append((chunk, embedding))



def cosine_similarity(a, b):
  dot_product = sum([x * y for x, y in zip(a, b)])
  norm_a = sum([x ** 2 for x in a]) ** 0.5
  norm_b = sum([x ** 2 for x in b]) ** 0.5
  return dot_product / (norm_a * norm_b)

def retrieve(query, top_n = 3):
  query_vector = ollama.embed(model = EMBEDDING_MODEL, input = query)["embeddings"][0]
  similarity_db = []
  for chunk, chunk_vector in vector_db:
    chunk_similarity = cosine_similarity(chunk_vector, query_vector)
    similarity_db.append((chunk, chunk_similarity))

  similarity_db.sort(key = lambda x:x[1], reverse=True)

  return similarity_db[:top_n]

##

#load dataset
dataset = []
with open('cats.txt', 'r', encoding = "utf-8") as file:
  dataset = file.readlines()
  print(f'Loaded {len(dataset)} entries')


for i, chunk in enumerate(dataset):
  add_chunk_to_database(chunk)


input_query = input('Ask me a question: ')
retrieved_knowledge = retrieve(input_query)

print('Retrieved knowledge:')
for chunk, similarity in retrieved_knowledge:
  print(f' - (similarity: {similarity:.2f}) {chunk}')

instruction_prompt = f'''You are a helpful chatbot.
Use only the following pieces of context to answer the question. Don't make up any new information:
{'\n'.join([f' - {chunk}' for chunk, similarity in retrieved_knowledge])}
'''

stream = ollama.chat(
  model=LANGUAGE_MODEL,
  messages=[
    {'role': 'system', 'content': instruction_prompt},
    {'role': 'user', 'content': input_query},
  ],
  stream=True,
)

# print the response from the chatbot in real-time
print('Chatbot response:')
for chunk in stream:
  print(chunk['message']['content'], end='', flush=True)




  
