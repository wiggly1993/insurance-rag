import pandas as pd
import json
from ask import free_llmapi_call
from read_db import retrieve
from openai import OpenAI
from dotenv import load_dotenv
import numpy as np
import time


load_dotenv()
client = OpenAI()


def llm_judge_opt(row, col):
    expected = row["expected"]
    answer = row[col]

    question = (f"look the expected answer is {expected} "
                f" and the answer given was {answer} "
                " you are just supposed to answer with ONLY 'True' "
                f" if both answers match logically. 'False' if they don't ")

    prompt = {"role": "user", "content": question}

    response = client.chat.completions.create(
        model="auto",
        temperature=0,
        messages=[prompt]) 

    answer = response.choices[0].message.content

    return answer.strip().lower() == "true"



def timed_retrieve(question):

    start = time.perf_counter()
    answer = retrieve(question, local_model=True)
    end = time.perf_counter()

    seconds = end - start

    return pd.Series([answer, seconds])




if __name__ == "__main__":

    with open("offline_llm.json", mode="r") as f:
        content = json.load(f)
        df_loaded = pd.DataFrame(content)

    print(df_loaded)

    # df_loaded[["online_llm_rag", "elapsed_time"]] = df_loaded["question"].apply(timed_retrieve)
 
    df_loaded["llm_judge"] = df_loaded.apply(llm_judge_opt, col="offline_llm_rag" ,axis=1)

    accuracy = np.sum(df_loaded["llm_judge"])/len(df_loaded["llm_judge"])
    average_time = np.sum(df_loaded["elapsed_time"])/len(df_loaded["elapsed_time"])

    print(accuracy)
    print(average_time)

    df_loaded.to_json("offline_final.json", indent=2, force_ascii=False, orient="records")


