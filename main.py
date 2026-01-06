from agno.agent import Agent
from agno.models.huggingface import HuggingFace
from agno.db.sqlite import SqliteDb
from agno.tools.csv_toolkit import CsvTools
from agno.tools.file import FileTools
from agno.tools.pandas import PandasTools
from agno.tools.visualization import VisualizationTools
from agno.tools.duckduckgo import DuckDuckGoTools
from agno.tools.python import PythonTools   
from agno.tools.shell import ShellTools
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


base_dir=Path(__file__).parent

data_dir=Path(__file__).parent / "data"
data_dir.mkdir(exist_ok=True)

model=HuggingFace(
    id="deepseek-ai/DeepSeek-R1"
)

db=SqliteDb(db_file="mermory.db",
            session_table="session_table")


data_loader_agent=Agent(
    id='data_loader_agent',
    name="Data Loader Agent",
    model=model,
    db=db,
    add_history_to_context=True,
    num_history_runs=3,
    instructions=["You are an expert in loading csv files from the project folder",
                  "You have the capability to list down csv files and to read them",
                  "Make sure to not read moe than 20 to 30 rows inside the csv file",
                  "You can also search for the files in the project folder",
                  "You have the capability to list down files as well",
                  "If needed you can read and write files too",
                  "Make sure to read the csv files using only the csv tool"],
    tools=[CsvTools(
        csvs=[data_dir],
        enable_query_csv_file=False,
    ),
    FileTools(base_dir=base_dir)]
)

file_manager_agent=Agent(
    id="file_manager_agent",
    name="File Manager Agent",
    model=model,
    instructions=["You are an expert File Management Agent",
                  "Your task is to list down files when asked.",
                  "You can also read and write files",
                  "Make sure to never read csv files, you can only read them."],
    tools=[FileTools(base_dir=base_dir)]
)

data_manipulation_agent=Agent(
    id="data-manipulation-agent",
    name="Data Manipulation Agent",
    model=model,
    db=db,
    add_history_to_context=True,
    num_history_runs=3,
    search_session_history=True,
    instructions=['You are expert in handling pandas operation.',
                  'You can create dataframe and also perform operations on it.'
                  'You also have access to tools which can search for data files.',
                ],
    tools=[PandasTools(),FileTools(base_dir=base_dir)]
)

visualizaion_agent=Agent(
    id="visualizaion_agent",
    name="Visualization Agent",
    model=model,
    db=db,
    add_history_to_context=True,
    num_history_runs=3,
    tools=[PandasTools(),FileTools(base_dir=base_dir),VisualizationTools("plots")],
    instructions=[
        "You are an expert in creating plot using matplotlib",
        "You have access to the files tool to list down the data files in the project folder. ",
        "You also have access to pandas tools that can run pandas specific code that will be used as an input to create charts.",
        "You can creat charts like bar plots, pie charts ,line plots, histograms and scatter plots",
        "Use bar plots and histograms to plot univariate charts on catergorical and numberical columsn respectively",
        "when studying the relationship between two numerical columns you can use scatter plot."
    ]
    
)

coding_agent=Agent(
    id="coding-agent",
    name="Coding Agent",
    db=db,
    add_culture_to_context=True,
    num_history_runs=5,
    read_chat_history=True,
    model=model,
    tools=[DuckDuckGoTools(),PythonTools(base_dir=base_dir),ShellTools(base_dir=base_dir)],
    instructions=["You are an expert coding agent, proficient in writing python code.",
                  "Your main task is to write code specific to machine learning",
                  "You may be using numpy,pandas,sklearn,scipy etc in your code.",
                  "You have access to tool that can list files in the directory and can read them.",
                  "You will be used to write python code for ML and Data Science specific tasks such as Data Cleaning,Feature Engineering,Model Training and Model Evaluation."
                  "The python tools also lets you create python files and write them , you can also run them to get the desired output.",
                  "You also have web search capabililty in case you need to access the latest documentation from the web.",
                  "Make sure to get the code reviewed by the user and only write it into file when the user accepts it.",
                  "If you want to add packages use the shell tool and use the command `uv add <package_name>.`",
                  "Don't use the shell tool to execute any other command than the one above mentioned."]
)


shell_agent=Agent(
    id="shell_agent",
    name="Shell Agent",
    model=model,
    db=db,
    add_culture_to_context=True,
    tools=[ShellTools(base_dir=base_dir)],
    instructions=["You have the capability to run shell commands.",
                  "Use this capability with extreme caution ",
                  "Only use the shell tool capability if unable to execute the python file.",
                  "Use the command `uv run <python_file.py>`",
                  "Don't use the shell tool for commands that can make changes in the project behaviour",
                  "Just use it to read the project structure ,files or to run files."
                  "Don't delete any file."]
)
if __name__=="__main__":
    visualizaion_agent.cli_app()