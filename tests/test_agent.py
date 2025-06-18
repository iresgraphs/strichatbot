import unittest
import pandas as pd
from src.agent import Agent

class TestAgent(unittest.TestCase):
    def setUp(self):
        # Minimal DataFrame for testing
        data = {
            'SECT': ['ALLSEC', 'TC'],
            'CLASS': ['STRI', 'STRI'],
            'COUNTRY': ['AUS', 'FRA'],
            'YEARS': ['[2014,2015]', '[2014,2015]'],
            'SCORES': ['[0.2,0.3]', '[0.5,0.6]']
        }
        self.df = pd.DataFrame(data)
        self.agent = Agent(self.df, model="gpt-4o-mini", max_tokens=50)
    
    def test_classify_query(self):
        queries = [
            "What is the STRI for Australia in telecommunications?",
            "Compare STRI scores for Australia and France in 2014",
            "Show me the STRI for all sectors in 2020",
            "What is the definition of broadcasting sector?",
            "List all countries with STRI above 0.5 in 2015",
            "How did France's STRI change from 2014 to 2015?",
            "Which sector had the lowest STRI in Australia?",
            "Give me the STRI scores for France in all sectors",
            "What is the average STRI for telecommunications sector?",
            "Show STRI trends for Australia",
            "Explain the STRI methodology",
            "What are the top 3 countries with the highest STRI in 2014?",
            "Provide STRI scores for Australia and France in telecommunications",
            "What does STRI stand for?",
            "What's the weather like in Australia?"
        ]
        expected_classes = [1, 3, 2, 4, 1, 3, 1, 1, 1, 2, 4, 3, 3, 4, 5]
        for query, expected_class in zip(queries, expected_classes):
            with self.subTest(query=query):
                q_class = self.agent.classify_query(query)
                self.assertEqual(q_class, expected_class)

    # def test_preprocess_query(self):
    #     query = "  Show me Australia  "
    #     processed = self.agent.preprocess_query(query, 1)
    #     self.assertEqual(processed, "show me australia")

    # def test_generate_response(self):
    #     query = "show me australia"
    #     response = self.agent.generate_response(query)
    #     self.assertIn("Response for query", response)

    # def test_ask_handles_exception(self):
    #     # Force an error by monkeypatching classify_query
    #     self.agent.classify_query = lambda q: 1/0  # Division by zero
    #     response = self.agent.ask("test")
    #     self.assertIn("An error occurred", response)

    # You can add more tests for classify_query if you mock OpenAI responses

if __name__ == "__main__":
    unittest.main()