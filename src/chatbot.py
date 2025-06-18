# chatbot.py
import os
import logging

import pandas as pd
import matplotlib.pyplot as plt

import openai
from langchain_openai import ChatOpenAI
from langchain_experimental.agents.agent_toolkits import create_pandas_dataframe_agent
from langchain.agents.agent_types import AgentType

from .config import OPENAI_API_KEY
from .prompt import PREFIX, SUFFIX, GPT_PROMPT
from .plot_tools import plot_tool

class Chatbot:
    def __init__(self, df: pd.DataFrame, model: str = "gpt-4o-mini", max_tokens: int = 200) -> None:
        """Initialize chatbot with advanced configuration"""
        os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY

        self.df = df
        self.llm = ChatOpenAI(
            #api_token=OPENAI_API_KEY,
            model=model,
            temperature=0,
            max_tokens=max_tokens
        )

        self.agent = create_pandas_dataframe_agent(
            self.llm,
            self.df,
            agent_type=AgentType.OPENAI_FUNCTIONS,
            tools=[plot_tool],
            prefix=PREFIX,
            suffix=SUFFIX,
            verbose=True,
            allow_dangerous_code=True,
            handle_parsing_errors=True,
        )

        self.logger = logging.getLogger(__name__)
        #openai.api_key = OPENAI_API_KEY

    def ask(self, query: str) -> str:
        """Process query with enhanced error handling and visualization support"""
        try:
            # Process query with visualization capability
            response = self.agent.invoke(query)
            
            # Check if a plot was generated and save it if so
            plot_path = None
            if plt.get_fignums():
                plot_path = "latest_plot.png"
                plt.savefig(plot_path)
                plt.close('all')

            # Generate natural language explanation

            gpt_response = openai.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": GPT_PROMPT},
                    {"role": "user", "content": f"Explain these insights: {response}"}
                ]
            ).choices[0].message.content

            return response


        except Exception as e:
            self.logger.error(f"Query failed: {str(e)}")
            return f"⚠️ Analysis error: {str(e)}", None