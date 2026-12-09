from llm import LLM

if __name__ == '__main__':

    llm = LLM(model="gemma4:e4b")
    response = llm.generate([{"role": "user", "content": "Hello, who are you!"}])
    print(response.content)
    print(response)

