from agno.agent import Agent
from agno.models.huggingface import HuggingFace
from agno.db.sqlite import SqliteDb
from agno.tools.csv_toolkit import CsvTools
from agno.tools.file import FileTools
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


base_dir=Path(__file__).parent

data_dir=Path(__file__).parent / "data"
data_dir.mkdir(exist_ok=True)

model=HuggingFace(
    id="meta-llama/Meta-Llama-3-8B-Instr"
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

if __name__=="__main__":
    data_loader_agent.cli_app()