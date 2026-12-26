from agent import TinyAgent
from llm import LLM
from memory import Memory

llm = LLM(model="gemma3:4b")
memory = Memory()

agent = TinyAgent(llm=llm, memory=memory)

response = agent.run("Hi, I am Vipin. An Android developer.")

print(response)

print("-----------------------------------------------------")
response = agent.run("What was my name?")
print(response)
print("-----------------------------------------------------")
print(agent.memory.get_messages())
