import ollama
import pandas as pd
import sqlite3
import json
from sqlalchemy import create_engine


with open("./docs/kfz_police.txt", mode="r") as f:
    content = f.read()

# take the full file and turn it into usable chunks

chunk_list = content.split("§")
chunk_list = [chunk.strip() for chunk in chunk_list]

# now create an equivalent list but with embedded vectors instead

embedded_chunk_list = [ollama.embed(
                            model="nomic-embed-text",
                            input=chunk,).embeddings[0] for chunk in chunk_list]



# now create a df with these entries

df = pd.DataFrame(index=range(len(chunk_list)))
df["id"] = range(len(chunk_list))
df["source"] = "./docs/kfz_police.txt"
df["raw_text"] = chunk_list
# before storing the embedded vectors turn them into simple strings using json.dumps
embedded_chunk_list_str = [json.dumps(vec) for vec in embedded_chunk_list]
df["embedded_vector"] = embedded_chunk_list_str


# now store the df into rag.db using sqlite

engine = create_engine("sqlite:///rag.db")
#conn = sqlite3.connect("rag.db")
df.to_sql("chunks_table", engine, if_exists="replace", index=False)
#engine.close()