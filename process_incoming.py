import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np 
import joblib 
import requests


def create_embedding(text_list):
    # https://github.com/ollama/ollama/blob/main/docs/api.md#generate-embeddings
    r = requests.post("http://localhost:11434/api/embed", json={
        "model": "bge-m3",
        "input": text_list
    })

    embedding = r.json()["embeddings"] 
    return embedding

def inference(prompt):
    r = requests.post("http://localhost:11434/api/generate", json={
        # "model": "deepseek-r1",
        "model": "llama3.2",
        "prompt": prompt,
        "stream": False
    })

    response = r.json()
    # print(response)
    return response


def fmt(sec):
    return f"{int(sec//60)}:{int(sec%60):02d}"

df = joblib.load('embeddings.joblib')


incoming_query = input("Ask a Question: ")
question_embedding = create_embedding([incoming_query])[0] 

# Find similarities of question_embedding with other embeddings
# print(np.vstack(df['embedding'].values))
# print(np.vstack(df['embedding']).shape)
similarities = cosine_similarity(np.vstack(df['embedding']), [question_embedding]).flatten()
# print(similarities)
top_results = 5
THRESHOLD = 0.4   # test karke 0.3 se 0.5 ke beech adjust karna
# print(max_indx)
max_indx = [i for i in similarities.argsort()[::-1][:top_results] if similarities[i] >= THRESHOLD]

if not max_indx:
    print("Sorry, I can only answer questions related to the course.")
    exit()

new_df = df.loc[max_indx].copy()
new_df["start"] = new_df["start"].apply(fmt)
new_df["end"] = new_df["end"].apply(fmt)
# print(new_df[["title", "number", "text"]])

prompt = f'''I am teaching web development in my Sigma web development course. Below are video subtitle chunks with video title, video number, start time and end time (mm:ss), and the text spoken at that time.

{new_df[["title", "number", "start", "end", "text"]].to_json(orient="records")}
---------------------------------
User question: "{incoming_query}"

Answer in a natural, human way using ONLY the chunks above. Tell the user which video (title and number) and at what timestamp the topic is taught, and guide them to watch it. Do not mention the format of the chunks. If the chunks do not actually answer the question, reply exactly: "I could not find this in the course videos."
'''

with open("prompt.txt", "w") as f:
    f.write(prompt)

response = inference(prompt)["response"]
print(response)

with open("response.txt", "w") as f:
    f.write(response)
# for index, item in new_df.iterrows():
#     print(index, item["title"], item["number"], item["text"], item["start"], item["end"])
