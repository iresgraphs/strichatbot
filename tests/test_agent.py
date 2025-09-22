import unittest
import pandas as pd
from src.agent import Agent
from unittest.mock import patch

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

        expected_classes = [1, 3, 2, 4, 1, 3, 1, 1, 1, 2, 4, 3, 3, 4, 5]
        for query, expected_class in zip(queries, expected_classes):
            with self.subTest(query=query):
                q_class = self.agent.classify_query(query)
                self.assertEqual(q_class, expected_class)

    @patch('src.agent.openai.ChatCompletion.create')
    def test_standardize_query_structure(self, mock_openai):

        classes = [1, 3, 2, 4, 1, 3, 1, 1, 1, 2, 4, 3, 3, 4, 5]

        # Mock response (same for all just to test structure)
        mock_openai.return_value = {
            "choices": [
                {
                    "message": {
                        "content": '''{
                            "query_type": "mock",
                            "field": "value"
                        }'''
                    }
                }
            ]
        }

        for query, class_id in zip(queries, classes):
            with self.subTest(query=query):
                result = self.agent.standardize_query(query, class_id)
                self.assertIsInstance(result, dict)
                self.assertIn("query_type", result)

    @patch('src.agent.openai.ChatCompletion.create')
    def test_unrelated_query_standardization(self, mock_openai):
        mock_openai.return_value = {
            "choices": [
                {
                    "message": {
                        "content": '''{
                            "query_type": "unrelated",
                            "content": "What's the weather like in Australia?"
                        }'''
                    }
                }
            ]
        }

        result = self.agent.standardize_query("What's the weather like in Australia?", 5)
        self.assertEqual(result["query_type"], "unrelated")
        self.assertIn("content", result)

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