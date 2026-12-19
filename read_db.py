import ollama
import pandas as pd
import sqlite3
import json
from sqlalchemy import create_engine
import numpy as np
from ask import main_llm_call, free_llmapi_call





def cosine_sim(row):
    q = row["embedded_question"]
    chunk = row["embedded_vector"]
    upper = np.dot(q, chunk)
    bottom = np.linalg.norm(q) * np.linalg.norm(chunk)
    res = upper / bottom
    return res


# takes question and returns an llm response that is based on the
# cosine most similar chunks in rag.db
def retrieve(question, local_model=False):
        # we start by loading the existing rag.db file
    engine = create_engine("sqlite:///rag.db")
    df_loaded = pd.read_sql("SELECT * FROM chunks_table", engine)
    # necessary to turn string back into int vector 
    df_loaded["embedded_vector"] = df_loaded["embedded_vector"].apply(json.loads)


    ## overall the next goal is to embed the question and then
    ## calculate the similarity between the question and chunks
    # now lets take the question
    #now lets turn the question into a vector
    embedded_question = ollama.embed(
                model="nomic-embed-text",
                input=question,).embeddings[0]

    # turn the question into a matrix so we can insert it into df
    embedded_question = [embedded_question]*len(df_loaded)

    # now add this to the existing df 
    df_loaded["embedded_question"] = embedded_question

    # calc similarity score 
    df_loaded["score"] = df_loaded.apply(cosine_sim, axis=1)
    # sort it from highest to lowest
    df_loaded = df_loaded.sort_values(by="score", ascending=False)

    ## now we start working on the prompt for the llm
    # for this purpose we need the X best matches 
    chunk_texts = [text for text in df_loaded["raw_text"][:3]]
    chunk_texts = "\n\n".join(chunk_texts) 

    # with the matches ready we now can construct the prompt
    
    prompt = f"Answer this Question: '{question}' BUT USE ONLY with this info: {chunk_texts}"

    if not local_model:
        response = free_llmapi_call(prompt)

    if local_model:
        response = main_llm_call(prompt)
    

    return response



if __name__ == "__main__":
    pass