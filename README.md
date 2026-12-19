# insurance-rag

what: this project is about learning how to set up a RAG pipeline and compare the performance boost to general knowledge llms.

## how it works
1) we have turned our database with specific knowledge (fake insurance doc) into rag.db via embedding method (nomic-embed-text)
2) we built a function that turns any question we have into an embedded vector
3) we compare similarity (cosine) between vectorized question and every rag.db entry and take the top k
4) we feed the top-k entries together with the question (normal words) into an LLM
5) the llm makes the final call what the answer should be given these inputs
6) we get specific answer based on our database without having the llm to waste tokens and reading entire database

## results
- with RAG: 5/5 correct (1.0). without RAG: 1/5 (0.2), the llm just guesses.
- local llm (llama3.2:3b): 0.8 accuracy, ~5.1 s per answer
- cloud llm (FreeLLMAPI): 1.0 accuracy, ~0.29 s per answer
- checked by an llm judge with temperature 0, otherwise its verdicts flip between runs

## bonus
1) we compared the speed and accuracy between a local (private) llm and a cloud llm
2) we used FastAPI to check whether this pipeline would work as an app interface.
We introduced classes like AskRequest and AskResponse which are used to check the validity of the input and output (input here being the raw question and output being raw response).
3) we packed the whole app into a docker container

## run it
needs ollama running on the mac (`ollama serve`) and a FreeLLMAPI container.

```
docker build -t insurance-rag .
docker run -p 8000:8000 \
  -e OLLAMA_HOST=http://host.docker.internal:11434 \
  -e OPENAI_BASE_URL=http://host.docker.internal:3001/v1 \
  insurance-rag
```
then open `http://127.0.0.1:8000/docs` and try `POST /ask`.

## tech
python, FastAPI, pydantic, SQLAlchemy + SQLite, pandas, numpy, Ollama, OpenAI client, Docker