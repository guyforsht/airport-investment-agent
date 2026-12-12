"""Chat with the agent in the terminal, for development:  python cli.py

Type a question. "reset" starts a new conversation, "quit" leaves.
"""
from agent.agent import ask
from agent.llm import LLM
from agent.tools import Toolbox


def main() -> None:
    toolbox = Toolbox()
    llm = LLM()
    history: list[dict] = []
    print(f"Airport investment agent ({llm.model}). Data: {toolbox.period}. Type 'reset' or 'quit'.")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question in ("quit", "exit"):
            break
        if question == "reset":
            history = []
            print("New conversation.")
            continue
        if not question:
            continue
        reply = ask(question, history, llm, toolbox)
        history = reply.messages
        for call in reply.tool_calls:
            print(f"  [tool] {call['name']} {call['arguments']}")
        print("\n" + reply.text)


if __name__ == "__main__":
    main()
