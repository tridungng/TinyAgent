from llm import LLM

def print_hi(name):
    # Use a breakpoint in the code line below to debug your script.
    print(f'Hi, {name}')  # Press ⌘F8 to toggle the breakpoint.


# Press the green button in the gutter to run the script.
if __name__ == '__main__':

    llm = LLM(model="gemma4:e4b")
    response = llm.generate([{"role": "user", "content": "Hello, who are you!"}])
    print(response.content)
    print(response)

