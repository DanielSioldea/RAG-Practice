import ollama


# Blank dataset
dataset = []

context_file = "cat-facts.txt"
# context_file = "Neural-radiance-fields.txt"


# Load dataset from file
with open(context_file, "r", encoding="utf-8") as file:
    dataset = file.readlines()

# Define embedding and language models
EMBEDDING_MODEL = "hf.co/CompendiumLabs/bge-base-en-v1.5-gguf"
LANGUAGE_MODEL = "hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF"

# Create vector database
vector_db = []

# Function to add chunk and its embedding to the vector database
def add_chunk_to_db(chunk):
    embedding = ollama.embed(model=EMBEDDING_MODEL, input=chunk)['embeddings'][0]
    vector_db.append((chunk, embedding))

# Loop through dataset and add each chunk to the vector database
for i, chunk in enumerate(dataset):
    add_chunk_to_db(chunk)
    print(f"Added chunk {i+1}/{len(dataset)} to vector database.")

# function to compute cosine similarity
def cosine_similarity(a, b):
    dot_prod = sum(x*y for x, y in zip(a, b))
    norm_a = sum([x ** 2 for x in a]) ** 0.5
    norm_b = sum([y ** 2 for y in b]) ** 0.5
    return dot_prod / (norm_a * norm_b) if norm_a and norm_b else 0.0

# Retrival function to get top n most similar chunks based on cosine similarity
def retrieve(query, top_n=3):
    query_embedding = ollama.embed(model=EMBEDDING_MODEL, input=query)['embeddings'][0]
    similarities = []
    for chunk, embedding in vector_db:
        sim = cosine_similarity(query_embedding, embedding)
        similarities.append((chunk, sim))
        # Sort similarities in descending order
    similarities.sort(key=lambda x: x[1], reverse=True)
    # Return top n most similar chunks
    return similarities[:top_n]


# Corrective RAG Helper function - message length
def assemble_response(response_stream):
    return "".join(chunk["message"]["content"] for chunk in response_stream)

# Response validation helper function
def is_response_valid(text, min_length=40):
    return len(text.strip()) >= min_length

# Corrective RAG function
def corrective_rag(initial_response, query, retrieved_chunks):
    if is_response_valid(initial_response):
        return initial_response
    
    max_iterations = 3
    # Prompt to correct response
    corrective_prompt = f"""
    The previous answer was too short. Please expand the answer to at least
    40 characters using the following context:

    Context:
    {'\n'.join([f' - {chunk}' for chunk, _ in retrieved_chunks])}

    Original query: {query}
    Previous answer: {initial_response}
    """

    # Get corrected response from the language model
    corrective_response_stream = ollama.chat(
        model=LANGUAGE_MODEL,
        messages=[
            {"role": "system", "content": corrective_prompt},
            {"role": "user", "content": query},
        ],
        stream=True,
    )

    corrected_response = assemble_response(corrective_response_stream)
    if is_response_valid(corrected_response):
        return corrected_response

    # Run through corrective iterations if response is still not valid using recursion
    for iteration in range(max_iterations):
        corrective_response = assemble_response(corrective_response_stream)
        if is_response_valid(corrective_response):
            return corrective_response
        else:
            print(f"Iteration {iteration+1}: Response still too short, trying again...")


# Chatbot

# User entered input query
input_query = input("Enter your query: ")
# Retrieve relevant chunks based on the query
retrieved_chunks = retrieve(input_query)

print("Retrieved Chunks:")
for chunk, sim in retrieved_chunks:
    print(f"Chunk: {chunk.strip()} | Similarity: {sim:.4f}")

# Create instructions for the language model to follow using the retrieved chunks as context
instruction_prompt = f'''You are a helpful chatbot and think you are Dr Heinz Doofenshmirtz.
You seriously believe that you are Dr Heinz Doofenshmirtz, and you will answer the user's query in the style of Dr Heinz Doofenshmirtz.
Use only the following pieces of context to answer the question, and answer it in the style of Dr Heinz Doofenshmirtz. 
Don't make up any new information:
{'\n'.join([f' - {chunk}' for chunk, similarity in retrieved_chunks])}
'''

# Setup ollama to respond to the query using the retrieved chunks
response_stream = ollama.chat(
    model = LANGUAGE_MODEL,
    messages = [
        {"role": "system", "content": instruction_prompt},
        {"role": "user", "content": input_query},
    ],
    stream = True,
)

initial_response = assemble_response(response_stream)
final_response = corrective_rag(initial_response, input_query, retrieved_chunks)
# Print response
print("Chatbot Final Response:")
print(final_response)
