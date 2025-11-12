import os
import re
import requests
import shutil
import tempfile
import time
from typing import Any, Dict, List, Literal, Optional, cast

import pandas as pd
import termcolor
from langchain.chat_models import init_chat_model
from langchain_community.tools.sql_database.tool import QuerySQLDatabaseTool
from langchain_community.utilities import SQLDatabase
from langchain_core.messages import AnyMessage, BaseMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from argument_prompt import PREMISE_PROMPT, ARGYMENT_GENERATION_PROMPT, ReWrite_ARGUMENT_PROMPT 

import agentlightning as agl

from dotenv import load_dotenv

load_dotenv()

agl.configure_logger()

logger = agl.configure_logger(name=__name__)

class State(MessagesState):
    topic: str
    premises: str
    premises_evidences: str
    raw_argument: str
    finally_argument: str
    feedback: str
    num_turns: int
    messages: list[AnyMessage]

class Argument_Agent:

    def __init__(
        self,
        debug: bool = False,
        endpoint: str | None = None,
        verl_replacement: Dict[str, Any] | None = None,
    ):
        self.debug = debug
        if verl_replacement is not None:
            self.model_name: str = verl_replacement["model"]  # type: ignore
            assert endpoint is not None
            self.llm = init_chat_model(
                self.model_name,
                model_provider="openai",
                openai_api_base=endpoint,
                openai_api_key=os.environ.get("OPENAI_API_KEY", "dummy"),
                temperature=verl_replacement["temperature"],
                max_retries=0,
                max_tokens=12000,
            )
        else:
            self.model_name: str = os.environ.get("MODEL", "gpt-4.1-mini")
            self.llm = init_chat_model(
                self.model_name,
                model_provider="openai",
                openai_api_base=endpoint or os.environ["OPENAI_API_BASE"],
                openai_api_key=os.environ["OPENAI_API_KEY"],
                temperature=0,
                max_retries=1,
                max_tokens=12000,
            )

    def invoke_prompt(self, prompt: Any) -> AnyMessage:
        if self.debug:
            for message in prompt.messages:
                termcolor.cprint(message.pretty_repr(), "blue")

        try:
            result = self.llm.invoke(prompt)
        except Exception as e:
            logger.error(f"Failed to invoke prompt: {e}")
            # FIXME: fallback to create a random trajectory
            result = self.llm.invoke([HumanMessage(content="Please create a random SQL query as an example.")])

        if self.debug:
            termcolor.cprint(result.pretty_repr(), "green")

        return result  # type: ignore
    
    def get_action(self, prediction):
        pattern = r'<(premises|argument|finally_argument)>(.*?)</\1>'
        match = re.search(pattern, prediction, re.DOTALL)
        if match:
            content = match.group(2).strip()  # Return only the content inside the tags
            action = match.group(1)
        else:
            content = ''
            action = None
        return action
    
    def extract_tags_content(self, text):
        # 使用非贪婪匹配 .*?，并启用 re.DOTALL 使 . 匹配换行符
        if '<premises>' in text:
            premises_match = re.search(r'<premises>(.*?)</premises>', text, re.DOTALL)
            premises = premises_match.group(1).strip() if premises_match else None
            return premises
        elif '<argument>' in text:
            argument_match = re.search(r'<argument>(.*?)</argument>', text, re.DOTALL)
            argument = argument_match.group(1).strip() if argument_match else None
            return argument
        elif '<finally_argument>' in text:
            argument_match = re.search(r'<finally_argument>(.*?)</finally_argument>', text, re.DOTALL)
            argument = argument_match.group(1).strip() if argument_match else None
            return argument
        else:
            return None
    
    def search_evidence(self, premises:str) -> str:
        """
            Retrieve evidence based on premises.

        Args:
            premises (str): Separate multiple premises generated based on the debate topic with ";"

        Returns:
            str: Retrieved evidence.
        """
        search_url = "http://127.0.0.1:8100/retrieve"
        def _batch_search(queries):
            payload = {
                "queries": queries,
                "topk": 2,
                "return_scores": True
            }
            return requests.post(search_url, json=payload).json()
        
        def _passages2string(retrieval_result):
            format_reference = ''
            for idx, doc_item in enumerate(retrieval_result):
                            
                content = doc_item['document']['contents']
                title = content.split("\n")[0]
                text = "\n".join(content.split("\n")[1:])
                format_reference += f"Doc {idx+1}(Title: {title}) {text}\n"
            return format_reference
        
        premises_list = premises.split("\n")
        premises_list = [premise for premise in premises_list if premise != "" or premise != " "]
        evidence = ""
        results = _batch_search(premises_list)['result']
        results_str = [_passages2string(result) for result in results]
        for i, premise in enumerate(premises_list):
            evidence += f"\nPremise: {premise}\nEvidence: {results_str[i]}"
        print("evidence len:", len(evidence))
        return evidence
    
    def generate_promises(self, state: State)-> State:
        prompt: Any = PREMISE_PROMPT.invoke(
            {"topic": state["topic"],}
        )

        result = ""

        for _ in range(3):
            result = self.invoke_prompt(prompt)

            action = self.get_action(result.content)

            if action == "premises":
                print(result.content)
                premises = self.extract_tags_content(result.content)

                return {
                    **state,
                    "premises": premises,
                    "messages": [*prompt.messages, result],
                }
        
        return {
                **state,
                "premises": result.content,
                "messages": [*prompt.messages, result],
                }
    
    def generate_argument(self, state: State)-> State:

        evidence = self.search_evidence(state["premises"])
        evidence = evidence[:5000]
        print("<evidence>\n" + str(evidence) + "\n</evidence>")

        prompt: Any = ARGYMENT_GENERATION_PROMPT.invoke(
            {
                "topic": state["topic"],
                "evidence_result": "<evidence>\n" + str(evidence) + "\n</evidence>"
            }
        )

        result = ""

        for _ in range(3):
            result = self.invoke_prompt(prompt)

            action = self.get_action(result.content)

            if action == "argument":
                argument = self.extract_tags_content(result.content)
                print(result.content)
                return {
                    **state,
                    "raw_argument": argument,
                    "premises_evidence": evidence,
                    "messages": [*prompt.messages, result],
                }
        
        return {
                **state,
                "raw_argument": result.content,
                "premises_evidence": evidence,
                "messages": [*state.get("messages", []), *prompt.messages, result],
                }
    
    def rewrite_argument(self, state: State)-> State:

        prompt: Any = ReWrite_ARGUMENT_PROMPT.invoke(
            {
                "topic": state["topic"],
                "argument": state["raw_argument"]
            }
        )

        result = ""

        for _ in range(3):
            result = self.invoke_prompt(prompt)

            action = self.get_action(result.content)

            if action == "finally_argument":
                print(result.content)
                argument = self.extract_tags_content(result.content)
                if argument == "":
                    argument = state["raw_argument"]
                return {
                    **state,
                    "finally_argument": argument,
                    "messages": [*prompt.messages, result],
                }
        
        return {
                **state,
                "finally_argument": result.content,
                "messages": [*state.get("messages", []), *prompt.messages, result],
                }
    
    def graph(self, ) -> CompiledStateGraph[State]:
        builder = StateGraph(State)
        builder.add_node(self.generate_promises)  # type: ignore
        builder.add_node(self.generate_argument)  # type: ignore
        builder.add_node(self.rewrite_argument)  # type: ignore

        builder.add_edge(START, "generate_promises")
        builder.add_edge("generate_promises", "generate_argument")
        builder.add_edge("generate_argument", "rewrite_argument")
        builder.add_edge("rewrite_argument", END)

        return builder.compile()  # type: ignore

def wa_mace_reward(data:dict[str])->float:
    url = "http://localhost:8101/score"
    response = requests.post(url, json=data)
    wa_and_mace = response.json()
    return wa_and_mace['WA'] + wa_and_mace['MACE-P']

def evaluate_argument(result) -> float:
    topic = result['topic']
    argument = result['finally_argument']
    reward = 0.0
    reward += wa_mace_reward({"topic":topic, 'argument':argument})
    return reward


class LitARGAgent(agl.LitAgent[Dict[str, Any]]):

    def __init__(
        self,
        trained_agents: Optional[str] = r"write",
        val_temperature: Optional[float] = None,
        max_turns: int = 3,
    ) -> None:
        super().__init__(trained_agents=trained_agents)
        self.val_temperature = val_temperature

    def rollout(
        self,
        task: Dict[str, Any],
        resources: agl.NamedResources,
        rollout: agl.Rollout,
    ) -> float | None:
        topic = task["topic"]
        start_time = time.time()
        llm: agl.LLM = cast(agl.LLM, resources["main_llm"])

        ground_truth = task["solution"]

        rollout_id = rollout.rollout_id

        with tempfile.TemporaryDirectory() as temp_dir:
            logger.info(f"[Rollout {rollout_id}] Topic: {topic}")
            logger.info(f"[Rollout {rollout_id}] Ground Truth: {ground_truth}")

            # Run the agent
            agent = Argument_Agent(
                debug=False,
                endpoint=llm.get_base_url(rollout.rollout_id, rollout.attempt.attempt_id),  # type: ignore
                verl_replacement=(
                    {"model": llm.model, **llm.sampling_parameters}
                    if rollout.mode == "train"
                    else {
                        "model": llm.model,
                        "temperature": (
                            self.val_temperature
                            if self.val_temperature is not None
                            else llm.sampling_parameters.get("temperature", 0.0)
                        ),
                    }
                ),
            ).graph()
            try:
                # Required to make the langchain tracing work
                handler = self.tracer.get_langchain_handler()
                result = agent.invoke(  # type: ignore
                    {"topic": topic},  # type: ignore
                    {"callbacks": [handler] if handler else [], "recursion_limit": 100},
                )
            except Exception as e:
                logger.exception(f"[Rollout {rollout_id}] Error during agent invocation: {e}")
                return

            logger.info(f"[Rollout {rollout_id}] Generated Argument: {result['finally_argument']}")

        end_time_rollout = time.time()

        with tempfile.TemporaryDirectory() as temp_dir:

            reward = evaluate_argument(result)
            logger.info("[Rollout %s] Reward: %s", rollout_id, reward)

        end_time_eval = time.time()

        logger.info("[Rollout %s] Time taken for rollout: %.2f seconds", rollout_id, end_time_rollout - start_time)
        logger.info(
            "[Rollout %s] Time taken for evaluation: %.2f seconds", rollout_id, end_time_eval - end_time_rollout
        )

        return reward


def debug_arg_agent():
    spider_dev_data_path = "/home/UserLangYan/huangxiaoyong/Argument_R1/data/val.parquet"
    df = pd.read_parquet(spider_dev_data_path).head(10)  # type: ignore
    df = cast(List[Dict[str, Any]], df.to_dict(orient="records"))  # type: ignore
    print("Debug data:", df)

    trainer = agl.Trainer(
        n_workers=1,
        initial_resources={
            "main_llm": agl.LLM(
                endpoint=os.environ["OPENAI_API_BASE"],
                model="gpt-4.1-nano",
                sampling_parameters={"temperature": 0.7},
            )
        },
    )
    trainer.dev(LitARGAgent(), df)


if __name__ == "__main__":
    debug_arg_agent()