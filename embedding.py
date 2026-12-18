import os
from dotenv import load_dotenv
from openai import OpenAI
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()

openai_key = os.getenv("OPENAI_API_KEY")

client = OpenAI(api_key = openai_key)

response1 = client.embeddings.create(
    model="text-embedding-3-small",
    input="I love cats"
)

response2 = client.embeddings.create(
    model="text-embedding-3-small",
    input="I love kittens"
)
embedding1 = response1.data[0].embedding
embedding2 = response2.data[1].embedding

similarity = cosine_similarity([embedding1],[embedding2])

print(similarity[0][0])