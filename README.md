

# ASTRID

**ASTRID** (Assistant for the STRI Database) is a Streamlit-based conversational assistant designed to interact with the OECD STRI (Services Trade Restrictiveness Index) using the natural language. It leverages LLM-based agents to provide intelligent, data-driven responses for researchers, policymakers, and stakeholders in international trade.

## 🌍 Key Features

* 💬 Natural language interface to interact with the STRI dataset
* 📊 Intelligent querying and summarization using a custom-made agent
* 🧠 Custom prompts for better conversation quality
* 📁 Integrated with Streamlit for an easy-to-use frontend
* 📥 Feedback logging and output tracking
* 🔄 Modular code for easy extension

---

## 🗂️ Project Structure

```
STRI-CHATBOT/
│
├── .streamlit/              # Streamlit config files
├── src/                     # Main source code
│   ├── __pycache__/         # Compiled Python files
│   ├── agent.py             # LLM-based agent logic
│   ├── chatbot.py           # High-level chatbot orchestration
│   ├── config.py            # Configuration file
│   ├── data_loader.py       # STRI dataset loading/cleaning
│   └── prompt.py            # Prompt engineering and management
│
├── tests/                   # Unit or integration tests
├── app.py                   # Main Streamlit application
├── output.csv               # Restructured dataset
├── requirements.txt         # Project dependencies
├── README.md                # You're reading it!
└── stri_oecdstat_2014_2024_copy.xlsx  # Main dataset
```

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/yourusername/stri-chatbot.git
cd stri-chatbot
```

### 2. Set up your environment

```bash
python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Run the app

```bash
streamlit run app.py
```

---

## 🧠 How It Works

### Core Components Explained

#### `agent.py`
This module defines a custom conversational agent tailored for the STRI dataset, without relying on external frameworks like LangChain. It implements logic for interpreting user queries, accessing and querying the STRI data (provided as a Pandas DataFrame), and generating relevant responses. The agent supports intelligent lookups, filtering, and summarization based on natural language input. Additional features such as custom tools and context management can be integrated to improve reasoning and maintain conversation state.

#### `chatbot.py`
This script orchestrates the overall chatbot workflow. It manages the conversation loop, handling user inputs from the Streamlit interface and passing them to the agent for processing. It also captures the agent's responses and ensures they are displayed correctly in the UI. Additional logic for session management, error handling, and conversation history may be included here.

#### `data_loader.py`
This module is dedicated to loading, preprocessing, and cleaning the STRI dataset. It reads the Excel file (`stri_oecdstat_2014_2024_copy.xlsx`), handles missing values, normalizes column names, and prepares the data for efficient querying by the agent. Any data transformation or enrichment steps required for downstream analysis are implemented here.

#### `prompt.py`
This file contains the prompt templates and strategies used to guide the LLM's responses. Prompts are carefully engineered and optimized for the STRI domain, ensuring that the agent understands the context of user questions and provides accurate, relevant answers. This module may also include prompt chaining, context injection, and dynamic prompt generation based on user intent.

#### `app.py`
This is the main entry point for the Streamlit application. It defines the user interface, including input fields, chat history display, and feedback mechanisms. The app connects the frontend to the backend logic, invoking the chatbot and agent modules as needed to process user queries and display results in real time. It may also handle user authentication, session state, and logging of interactions for further analysis.


---

## 📝 Feedback and Logging
User feedback is stored in a separate online dataset. Comments and ratings submitted through the Streamlit interface are logged remotely, ensuring feedback is preserved across sessions and accessible for future improvements. No personal data is stored.

---

## 📊 Dataset

The dataset used is `stri_oecdstat_2014_2024_copy.xlsx`, sourced from [OECD STRI](https://www.oecd.org/trade/topics/services-trade/stri/).


---

## 🤝 Contributing

Pull requests are welcome! For major changes, please open an issue first.

---

## 📄 License

MIT License.