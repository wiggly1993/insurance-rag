from pydantic import BaseModel, ConfigDict
from fastapi import FastAPI
from read_db import retrieve

from ask import main_llm_call

server_link = "http://127.0.0.1:8000"

app = FastAPI()


class AskRequest(BaseModel):
    question: str

class AskResponse(BaseModel):
    answer: str




@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    question = req.question
    response = retrieve(question)
    response_obj = AskResponse(answer=response)

    return response_obj




if __name__ == "__main__":
    #@app.post("/claim", response_model=AskResponse)
    question = "Wie hoch ist der Selbstbehalt bei Glasbruch?"

    question_obj = AskRequest(question=question)
    response_obj = ask(req=question_obj)

    print(response_obj.answer)