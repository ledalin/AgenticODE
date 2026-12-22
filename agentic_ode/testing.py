"""Minimal checks of llm.py: build a model, ask it something, print the answer.

Run from the project root:  python -m agentic_ode.testing
"""
import logging

from langchain_core.messages import HumanMessage, SystemMessage

from agentic_ode.config import config
from agentic_ode.llm import _invoke, make_chat_model

# Show the INFO lines that llm.py logs for each call (model, time, token counts).
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

# # --- Demo 1: make_chat_model + LangChain's own invoke -----------------------
#print("=== Demo 1: make_chat_model ===")

# # Build the chat model configured for the planner role (Groq gpt-oss-120b by default).
#llm = make_chat_model(config.planner)

# # Send a plain prompt and print the model's answer.
#response = llm.invoke("What is the solution of the ODE dy/dt = -2y with y(0) = 1? Answer with only the solution")
#print(response.text)

# --- Demo 2: _invoke (llm.py's wrapper around invoke) -----------------------
print("\n=== Demo 2: _invoke ===")

# _invoke takes a list of messages: a system message sets the behaviour,
# the human message is the question.
messages = [
    SystemMessage("You are a coding assistant. Answer only the python code requested. As simple as possible."),
    HumanMessage("Give a python function that takes two ints and returns the sum"),
]

# role and attempt only label the log line; the answer comes back as plain text.
answer = _invoke(config.strategist, messages, role="demo", attempt=1)
print(answer)
