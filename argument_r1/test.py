from argument_agent import Argument_Agent
import os
from dotenv import load_dotenv

load_dotenv()

if __name__ == '__main__':
    mode = "train"
    agent = Argument_Agent(
            debug=False,
            endpoint=os.environ["OPENAI_API_BASE"],  # type: ignore
            verl_replacement=(
                {"model": "gpt-4.1-mini","temperature": 0.7,}
                if mode == "train"
                else {
                    "model": "gpt-4.1-mini",
                    "temperature": 0.7,
                }
            ),
        ).graph()
    
    print(agent.invoke({"topic":"All bigotry is wrong and immoral, no matter the perpetrator."}))