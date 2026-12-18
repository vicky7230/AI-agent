from agent import TinyAgent
from llm import LLM
from trajectory_wrapper import TrajectoryViewerWrapper

llm = LLM(model="gemma4:e4b")
agent = TinyAgent(llm)

response = agent.run("What is 2+2?")
print(response)

viewer = TrajectoryViewerWrapper(agent.trajectory)
print("Viewer saved to:", viewer.show())