import pandas as pd
import matplotlib.pyplot as plt
import os
from openai import OpenAI # Testing the async version is also on the table --> TBD

from .config import OPENAI_API_KEY, QUESTION_TYPES
from .prompt import CLASSIFICATION_PROMPT

class Agent:
    def __init__(self, df: pd.DataFrame, model: str = "gpt-4o-mini", max_tokens: int = 200) -> None:
        """Initialize the agent with the DataFrame and model configuration."""
        self.df = df
        self.model = model
        self.max_tokens = max_tokens
        self.client = OpenAI()


    def classify_query(self, query: str) -> int:
        """Classify the query to determine the type of response needed."""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {   
                    "role": "developer", "content": CLASSIFICATION_PROMPT
                },
                {
                    "role": "user", "content": query,
                },
            ],
            max_tokens=1,
            temperature=0
        )
        
        try:
            q_class = int(response.choices[0].message.content.strip())
        except Exception:
            q_class = 6  # Default to 'Other' if parsing fails

        return q_class
    
    def preprocess_query(self, query: str, q_class: int) -> str:
        """Preprocess the query to ensure it meets the expected format."""
        # Placeholder for actual preprocessing logic
        # This could involve cleaning the query, converting sector names to codes, etc.
        return query.strip().lower()
    
    def generate_response(self, query: str) -> str:
        """Generate a response based on the processed query."""
        # Placeholder for actual response generation logic
        # This would typically involve invoking the LLM with the query and DataFrame
        return f"Response for query: {query}"

    def ask(self, query: str) -> str:
        """Process the query and return a response."""
        try:
            # Classify the query
            q_class = self.classify_query(query)
            
            # Preprocess the query
            processed_query = self.preprocess_query(query, q_class)
            
            # Generate the response
            response = self.generate_response(processed_query)
            
            return response
        except Exception as e:
            # Handle exceptions gracefully
            return f"An error occurred while processing your query: {str(e)}"
        
