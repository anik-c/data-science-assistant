from agno.agent import Agent
from agno.models.huggingface import HuggingFace
from agno.db.sqlite import SqliteDb
from agno.tools.csv_toolkit import CsvTools
from agno.tools.file import FileTools
from agno.tools.pandas import PandasTools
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
if __name__=="__main__":
    data_loader_agent.cli_app()