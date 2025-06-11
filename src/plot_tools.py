import pandas as pd
import matplotlib.pyplot as plt
import tempfile
import traceback
from langchain.agents import Tool

# Function that executes plotting code
def safe_plot_executor(code: str, df: pd.DataFrame) -> str:
    # Safe globals: restrict access to only a few built-ins and libraries
    safe_globals = {
        "__builtins__": {},
        "df": df,
        "plt": plt,
        "pd": pd,
    }

    # Create temp file to save plot
    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
        safe_globals["plot_path"] = tmp.name
        code += f"\nplt.savefig(plot_path)\nplt.close()"

        try:
            exec(code, safe_globals)
            return f"Plot saved to {tmp.name}"
        except Exception as e:
            return f"Error in executing code:\n{traceback.format_exc()}"

# Tool that takes LLM-generated code as input
plot_tool = Tool(
    name="ExecutePlotCode",
    func=safe_plot_executor,
    description=(
        "Use this tool to create plots from the dataframe `df`. "
        "Write valid Python code using matplotlib to generate the plot. "
        "Don't use `show()`; save the plot using `plt.savefig(plot_path)` instead."
    )
)